use super::lossless::LosslessDecoder;
use crate::decoder::DecodingError;
use byteorder_lite::ReadBytesExt;
use std::io::{BufRead, Read};

use crate::alpha_blending::do_alpha_blending;

#[derive(Debug, Clone)]
pub(crate) struct WebPExtendedInfo {
    pub(crate) alpha: bool,

    pub(crate) canvas_width: u32,
    pub(crate) canvas_height: u32,

    #[allow(unused)]
    pub(crate) icc_profile: bool,
    pub(crate) exif_metadata: bool,
    pub(crate) xmp_metadata: bool,
    pub(crate) animation: bool,

    pub(crate) background_color: Option<[u8; 4]>,
    pub(crate) background_color_hint: [u8; 4],
}

/// Composites a frame onto a canvas.
///
/// Starts by filling the rectangle occupied by the previous frame with the background
/// color, if provided. Then copies or blends the frame onto the canvas.
#[allow(clippy::too_many_arguments)]
pub(crate) fn composite_frame(
    canvas: &mut [u8],
    canvas_width: u32,
    canvas_height: u32,
    clear_color: Option<[u8; 4]>,
    frame: &[u8],
    frame_offset_x: u32,
    frame_offset_y: u32,
    frame_width: u32,
    frame_height: u32,
    frame_has_alpha: bool,
    frame_use_alpha_blending: bool,
    previous_frame_width: u32,
    previous_frame_height: u32,
    previous_frame_offset_x: u32,
    previous_frame_offset_y: u32,
) {
    let frame_is_full_size = frame_offset_x == 0
        && frame_offset_y == 0
        && frame_width == canvas_width
        && frame_height == canvas_height;

    if frame_is_full_size && !frame_use_alpha_blending {
        if frame_has_alpha {
            canvas.copy_from_slice(frame);
        } else {
            for (input, output) in frame.chunks_exact(3).zip(canvas.chunks_exact_mut(4)) {
                output[..3].copy_from_slice(input);
                output[3] = 255;
            }
        }
        return;
    }

    // Clear rectangle occupied by previous frame.
    // The canvas is always RGBA (4 bytes/pixel) regardless of whether the
    // current frame carries alpha, so we always clear with 4-byte pixels.
    // Disposal applies to the previous frame's rectangle only, no matter how
    // large the current frame is.
    if let Some(clear_color) = clear_color {
        let previous_frame_is_full_size = previous_frame_offset_x == 0
            && previous_frame_offset_y == 0
            && previous_frame_width == canvas_width
            && previous_frame_height == canvas_height;

        if previous_frame_is_full_size {
            for pixel in canvas.chunks_exact_mut(4) {
                pixel.copy_from_slice(&clear_color);
            }
        } else {
            for y in 0..previous_frame_height as usize {
                for x in 0..previous_frame_width as usize {
                    let canvas_index = ((x + previous_frame_offset_x as usize)
                        + (y + previous_frame_offset_y as usize) * canvas_width as usize)
                        * 4;

                    let output = &mut canvas[canvas_index..][..4];
                    output.copy_from_slice(&clear_color);
                }
            }
        }
    }

    let width = frame_width.min(canvas_width.saturating_sub(frame_offset_x)) as usize;
    let height = frame_height.min(canvas_height.saturating_sub(frame_offset_y)) as usize;

    if frame_has_alpha && frame_use_alpha_blending {
        for y in 0..height {
            for x in 0..width {
                let frame_index = (x + y * frame_width as usize) * 4;
                let canvas_index = ((x + frame_offset_x as usize)
                    + (y + frame_offset_y as usize) * canvas_width as usize)
                    * 4;

                let input = &frame[frame_index..][..4];
                let output = &mut canvas[canvas_index..][..4];

                let blended =
                    do_alpha_blending(input.try_into().unwrap(), output.try_into().unwrap());
                output.copy_from_slice(&blended);
            }
        }
    } else if frame_has_alpha {
        for y in 0..height {
            let frame_index = (y * frame_width as usize) * 4;
            let canvas_index = (frame_offset_x as usize
                + (y + frame_offset_y as usize) * canvas_width as usize)
                * 4;

            canvas[canvas_index..][..width * 4].copy_from_slice(&frame[frame_index..][..width * 4]);
        }
    } else {
        for y in 0..height {
            let index = (y * frame_width as usize) * 3;
            let canvas_index = (frame_offset_x as usize
                + (y + frame_offset_y as usize) * canvas_width as usize)
                * 4;
            let input = &frame[index..][..width * 3];
            let output = &mut canvas[canvas_index..][..width * 4];

            for (input, output) in input.chunks_exact(3).zip(output.chunks_exact_mut(4)) {
                output[..3].copy_from_slice(input);
                output[3] = 255;
            }
        }
    }
}

/// Applies the alpha plane from an `ALPH` chunk to an RGBA image
#[cfg_attr(
    all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")),
    multiversion::multiversion(targets = "simd")
)]
pub(crate) fn apply_alpha_channel(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    alpha_chunk: &AlphaChunk,
) {
    // Reachable on animated ALPH+VP8 with height == 0 under UpsamplingMethod::Simple (removable once #219 lands).
    if width == 0 || height == 0 {
        return;
    }
    let row_bytes = width * 4;
    let rgba = &mut rgba[..row_bytes * height];
    let alpha = &alpha_chunk.data[..width * height];

    if matches!(alpha_chunk.filtering_method, FilteringMethod::None) {
        for (px, &a) in rgba.chunks_exact_mut(4).zip(alpha) {
            px[3] = a;
        }
        return;
    }

    let (first_rgba, rest_rgba) = rgba.split_at_mut(row_bytes);
    let (first_alpha, rest_alpha) = alpha.split_at(width);
    let mut left = 0u8;
    for (px, &d) in first_rgba.chunks_exact_mut(4).zip(first_alpha) {
        left = left.wrapping_add(d);
        px[3] = left;
    }

    match alpha_chunk.filtering_method {
        FilteringMethod::None => unreachable!(),
        FilteringMethod::Horizontal => {
            let mut prev_first = first_rgba[3];
            for (rgba_row, alpha_row) in rest_rgba
                .chunks_exact_mut(row_bytes)
                .zip(rest_alpha.chunks_exact(width))
            {
                let mut left = prev_first.wrapping_add(alpha_row[0]);
                rgba_row[3] = left;
                prev_first = left;
                for (px, &d) in rgba_row[4..].chunks_exact_mut(4).zip(&alpha_row[1..]) {
                    left = left.wrapping_add(d);
                    px[3] = left;
                }
            }
        }
        FilteringMethod::Vertical => {
            let mut prev_rgba: &[u8] = first_rgba;
            for (rgba_row, alpha_row) in rest_rgba
                .chunks_exact_mut(row_bytes)
                .zip(rest_alpha.chunks_exact(width))
            {
                for ((px, prev_px), &d) in rgba_row
                    .chunks_exact_mut(4)
                    .zip(prev_rgba.chunks_exact(4))
                    .zip(alpha_row)
                {
                    px[3] = prev_px[3].wrapping_add(d);
                }
                prev_rgba = rgba_row;
            }
        }
        FilteringMethod::Gradient => {
            let mut prev_rgba: &[u8] = first_rgba;
            for (rgba_row, alpha_row) in rest_rgba
                .chunks_exact_mut(row_bytes)
                .zip(rest_alpha.chunks_exact(width))
            {
                let mut top_left = prev_rgba[3];
                let mut left = top_left.wrapping_add(alpha_row[0]);
                rgba_row[3] = left;
                for ((px, prev_px), &d) in rgba_row[4..]
                    .chunks_exact_mut(4)
                    .zip(prev_rgba[4..].chunks_exact(4))
                    .zip(&alpha_row[1..])
                {
                    let top = prev_px[3];
                    let pred = (i16::from(left) + i16::from(top) - i16::from(top_left))
                        .clamp(0, 255) as u8;
                    left = pred.wrapping_add(d);
                    px[3] = left;
                    top_left = top;
                }
                prev_rgba = rgba_row;
            }
        }
    }
}

pub(crate) fn read_extended_header<R: Read>(
    reader: &mut R,
) -> Result<WebPExtendedInfo, DecodingError> {
    let chunk_flags = reader.read_u8()?;

    let icc_profile = chunk_flags & 0b00100000 != 0;
    let alpha = chunk_flags & 0b00010000 != 0;
    let exif_metadata = chunk_flags & 0b00001000 != 0;
    let xmp_metadata = chunk_flags & 0b00000100 != 0;
    let animation = chunk_flags & 0b00000010 != 0;

    // reserved bytes are ignored
    let _reserved_bytes = read_3_bytes(reader)?;

    let canvas_width = read_3_bytes(reader)? + 1;
    let canvas_height = read_3_bytes(reader)? + 1;

    //product of canvas dimensions cannot be larger than u32 max
    if u32::checked_mul(canvas_width, canvas_height).is_none() {
        return Err(DecodingError::ImageTooLarge);
    }

    let info = WebPExtendedInfo {
        icc_profile,
        alpha,
        exif_metadata,
        xmp_metadata,
        animation,
        canvas_width,
        canvas_height,
        background_color_hint: [0; 4],
        background_color: None,
    };

    Ok(info)
}

pub(crate) fn read_3_bytes<R: Read>(reader: &mut R) -> Result<u32, DecodingError> {
    let mut buffer: [u8; 3] = [0; 3];
    reader.read_exact(&mut buffer)?;
    let value: u32 =
        (u32::from(buffer[2]) << 16) | (u32::from(buffer[1]) << 8) | u32::from(buffer[0]);
    Ok(value)
}

#[derive(Debug)]
pub(crate) struct AlphaChunk {
    _preprocessing: bool,
    pub(crate) filtering_method: FilteringMethod,
    pub(crate) data: Vec<u8>,
}

#[derive(Debug, Copy, Clone)]
pub(crate) enum FilteringMethod {
    None,
    Horizontal,
    Vertical,
    Gradient,
}

pub(crate) fn read_alpha_chunk<R: BufRead>(
    reader: &mut R,
    width: u16,
    height: u16,
) -> Result<AlphaChunk, DecodingError> {
    let info_byte = reader.read_u8()?;

    let preprocessing = (info_byte & 0b00110000) >> 4;
    let filtering = (info_byte & 0b00001100) >> 2;
    let compression = info_byte & 0b00000011;

    let preprocessing = match preprocessing {
        0 => false,
        1 => true,
        _ => return Err(DecodingError::InvalidAlphaPreprocessing),
    };

    let filtering_method = match filtering {
        0 => FilteringMethod::None,
        1 => FilteringMethod::Horizontal,
        2 => FilteringMethod::Vertical,
        3 => FilteringMethod::Gradient,
        _ => unreachable!(),
    };

    let lossless_compression = match compression {
        0 => false,
        1 => true,
        _ => return Err(DecodingError::InvalidCompressionMethod),
    };

    let data = if lossless_compression {
        let mut decoder = LosslessDecoder::new(reader);

        let mut data = vec![0; usize::from(width) * usize::from(height) * 4];
        decoder.decode_frame(u32::from(width), u32::from(height), true, &mut data)?;

        let mut green = vec![0; usize::from(width) * usize::from(height)];
        for (rgba_val, green_val) in data.chunks_exact(4).zip(green.iter_mut()) {
            *green_val = rgba_val[1];
        }
        green
    } else {
        let mut framedata = vec![0; width as usize * height as usize];
        reader.read_exact(&mut framedata)?;
        framedata
    };

    let chunk = AlphaChunk {
        _preprocessing: preprocessing,
        filtering_method,
        data,
    };

    Ok(chunk)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression test: clearing the canvas for a non-alpha frame used 3-byte
    /// stride on the always-RGBA canvas, corrupting pixel alignment.
    #[test]
    fn dispose_clear_fullsize_rgb_frame() {
        let w = 4u32;
        let h = 4u32;
        let mut canvas = vec![0xAA_u8; (w * h * 4) as usize];
        let frame = vec![0xFF_u8; (w * h * 3) as usize];

        composite_frame(
            &mut canvas,
            w,
            h,
            Some([0, 0, 0, 0]),
            &frame,
            0,
            0,
            w,
            h,
            false, // frame_has_alpha
            true,  // frame_use_alpha_blending (forces slow path)
            w,
            h,
            0,
            0,
        );

        for (i, pixel) in canvas.chunks_exact(4).enumerate() {
            assert_eq!(
                pixel,
                [0xFF, 0xFF, 0xFF, 0xFF],
                "pixel {i} corrupted: {pixel:?}"
            );
        }
    }

    /// Regression test: sub-frame clear used 3-byte indexing on RGBA canvas.
    #[test]
    fn dispose_clear_subframe_rgb_frame() {
        let canvas_w = 8u32;
        let canvas_h = 8u32;
        let mut canvas = vec![0xAA_u8; (canvas_w * canvas_h * 4) as usize];

        let prev_x = 2u32;
        let prev_y = 2u32;
        let prev_w = 4u32;
        let prev_h = 4u32;

        let frame_w = 4u32;
        let frame_h = 4u32;
        let frame = vec![0xFF_u8; (frame_w * frame_h * 3) as usize];

        composite_frame(
            &mut canvas,
            canvas_w,
            canvas_h,
            Some([0, 0, 0, 0]),
            &frame,
            0,
            0,
            frame_w,
            frame_h,
            false,
            true,
            prev_w,
            prev_h,
            prev_x,
            prev_y,
        );

        let stride = canvas_w as usize * 4;

        // Previous-frame rectangle should be cleared to [0,0,0,0].
        // Only check the region cleared but NOT overwritten by the new frame.
        for y in prev_y as usize..(prev_y + prev_h) as usize {
            for x in prev_x as usize..(prev_x + prev_w) as usize {
                let idx = y * stride + x * 4;
                let pixel = &canvas[idx..idx + 4];
                if x >= frame_w as usize || y >= frame_h as usize {
                    assert_eq!(
                        pixel,
                        [0, 0, 0, 0],
                        "prev-frame pixel ({x},{y}) not cleared: {pixel:?}"
                    );
                }
            }
        }

        // New frame region should be opaque white from RGB→RGBA.
        for y in 0..frame_h as usize {
            for x in 0..frame_w as usize {
                let idx = y * stride + x * 4;
                let pixel = &canvas[idx..idx + 4];
                assert_eq!(
                    pixel,
                    [0xFF, 0xFF, 0xFF, 0xFF],
                    "new-frame pixel ({x},{y}) wrong: {pixel:?}"
                );
            }
        }

        // Pixels outside both rectangles should be untouched.
        let pixel = &canvas[7 * 4..7 * 4 + 4];
        assert_eq!(pixel, [0xAA, 0xAA, 0xAA, 0xAA], "untouched pixel modified");
    }

    fn apply_alpha_reference(rgba: &mut [u8], width: usize, height: usize, chunk: &AlphaChunk) {
        for y in 0..height {
            for x in 0..width {
                let at = |cx: usize, cy: usize| rgba[(cy * width + cx) * 4 + 3];
                let pred = match chunk.filtering_method {
                    FilteringMethod::None => 0,
                    FilteringMethod::Horizontal => match (x, y) {
                        (0, 0) => 0,
                        (0, y) => at(0, y - 1),
                        (x, y) => at(x - 1, y),
                    },
                    FilteringMethod::Vertical => match (x, y) {
                        (0, 0) => 0,
                        (x, 0) => at(x - 1, 0),
                        (x, y) => at(x, y - 1),
                    },
                    FilteringMethod::Gradient => {
                        let (l, t, tl) = match (x, y) {
                            (0, 0) => (0, 0, 0),
                            (0, y) => (at(0, y - 1), at(0, y - 1), at(0, y - 1)),
                            (x, 0) => (at(x - 1, 0), at(x - 1, 0), at(x - 1, 0)),
                            (x, y) => (at(x - 1, y), at(x, y - 1), at(x - 1, y - 1)),
                        };
                        (i16::from(l) + i16::from(t) - i16::from(tl)).clamp(0, 255) as u8
                    }
                };
                let idx = y * width + x;
                rgba[idx * 4 + 3] = pred.wrapping_add(chunk.data[idx]);
            }
        }
    }

    #[test]
    fn apply_alpha_channel_matches_per_pixel_reference() {
        for &(w, h) in &[
            (0, 0),
            (0, 3),
            (3, 0),
            (1, 1),
            (1, 7),
            (7, 1),
            (2, 2),
            (13, 11),
        ] {
            let n = w * h;
            let data: Vec<u8> = (0..n)
                .map(|i: usize| ((i.wrapping_mul(173).wrapping_add(i >> 2) ^ 0xA5) & 0xFF) as u8)
                .collect();
            let base: Vec<u8> = (0..n * 4)
                .map(|i: usize| ((i.wrapping_mul(37).wrapping_add(11)) & 0xFF) as u8)
                .collect();
            for filtering_method in [
                FilteringMethod::None,
                FilteringMethod::Horizontal,
                FilteringMethod::Vertical,
                FilteringMethod::Gradient,
            ] {
                let chunk = AlphaChunk {
                    _preprocessing: false,
                    filtering_method,
                    data: data.clone(),
                };
                let (mut got, mut want) = (base.clone(), base.clone());
                apply_alpha_channel(&mut got, w, h, &chunk);
                apply_alpha_reference(&mut want, w, h, &chunk);
                assert_eq!(got, want, "{filtering_method:?} {w}x{h}");
            }
        }
    }

    /// Regression test: disposing a sub-frame to background must only clear
    /// that sub-frame's rectangle, even if the next frame covers the canvas.
    #[test]
    fn dispose_clear_only_previous_rect_for_fullsize_frame() {
        let w = 4u32;
        let h = 2u32;
        let mut canvas = vec![0u8; (w * h * 4) as usize];
        for pixel in canvas.chunks_exact_mut(4) {
            pixel.copy_from_slice(&[200, 100, 50, 255]);
        }
        // Fully transparent, full-size, alpha-blended frame.
        let frame = vec![0u8; (w * h * 4) as usize];

        // The canvas starts with the opaque color that should survive outside
        // the previous frame's rectangle. The previous frame covered a 2x2
        // area at the right edge; disposal should clear only that area before
        // compositing the current frame.
        composite_frame(
            &mut canvas,
            w,
            h,
            Some([0, 0, 0, 0]),
            &frame,
            0,
            0,
            w,
            h,
            true, // frame_has_alpha
            true, // frame_use_alpha_blending
            2,
            2,
            2,
            0,
        );

        for (i, pixel) in canvas.chunks_exact(4).enumerate() {
            let x = i % w as usize;
            let expected = if x >= 2 {
                [0, 0, 0, 0]
            } else {
                [200, 100, 50, 255]
            };
            assert_eq!(pixel, expected, "pixel {i} wrong: {pixel:?}");
        }
    }
}
