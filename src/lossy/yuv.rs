//! Utilities for doing the YUV -> RGB conversion
//! The images are encoded in the Y'CbCr format as detailed here: <https://en.wikipedia.org/wiki/YCbCr>
//! so need to be converted to RGB to be displayed
//! To do the YUV -> RGB conversion we need to first decide how to map the yuv values to the pixels
//! The y buffer is the same size as the pixel buffer so that maps 1-1 but the
//! u and v buffers are half the size of the pixel buffer so we need to scale it up
//! The simple way to upscale is just to take each u/v value and associate it with the 4
//! pixels around it e.g. for a 4x4 image:
//!
//! ||||||
//! |yyyy|
//! |yyyy|
//! |yyyy|
//! |yyyy|
//! ||||||
//!
//! |||||||
//! |uu|vv|
//! |uu|vv|
//! |||||||
//!
//! Then each of the 2x2 pixels would match the u/v from the same quadrant
//!
//! However fancy upsampling is the default for libwebp which does a little more work to make the values smoother
//! It interpolates u and v so that for e.g. the pixel 1 down and 1 from the left the u value
//! would be (9*u0 + 3*u1 + 3*u2 + u3 + 8) / 16 and similar for the other pixels
//! The edges are mirrored, so for the pixel 1 down and 0 from the left it uses (9*u0 + 3*u2 + 3*u0 + u2 + 8) / 16

/// Fills an rgb buffer with the image from the yuv buffers
/// Size of the buffer is assumed to be correct
/// BPP is short for bytes per pixel, allows both rgb and rgba to be decoded
pub(crate) fn fill_rgb_buffer_fancy<const BPP: usize>(
    buffer: &mut [u8],
    y_buffer: &[u8],
    u_buffer: &[u8],
    v_buffer: &[u8],
    width: usize,
    height: usize,
    buffer_width: usize,
) {
    // buffer width is always even so don't need to do div_ceil
    let chroma_buffer_width = buffer_width / 2;
    let chroma_width = width.div_ceil(2);

    // fill top row first since it only uses the top u/v row
    let top_row_y = &y_buffer[..width];
    let top_row_u = &u_buffer[..chroma_width];
    let top_row_v = &v_buffer[..chroma_width];
    let top_row_buffer = &mut buffer[..width * BPP];
    fill_row_fancy_with_1_uv_row::<BPP>(top_row_buffer, top_row_y, top_row_u, top_row_v);

    let mut main_row_chunks = buffer[width * BPP..].chunks_exact_mut(width * BPP * 2);
    // the y buffer iterator limits the end of the row iterator so we need this end index
    let end_y_index = height * buffer_width;
    let mut main_y_chunks = y_buffer[buffer_width..end_y_index].chunks_exact(buffer_width * 2);
    let mut main_u_windows = u_buffer
        .windows(chroma_buffer_width * 2)
        .step_by(chroma_buffer_width);
    let mut main_v_windows = v_buffer
        .windows(chroma_buffer_width * 2)
        .step_by(chroma_buffer_width);

    if height > 2 {
        // The first half holds the interpolated U components, the second half the interpolated V components.
        // They are allocated as one Vec for efficiency (only one allocation) even though they are 2 Vecs logically.
        // That is why it is `2 * width` long.
        // This allocation and zero-initialization is done once per image/frame and does not show up on the profiler.
        let mut upsampled = vec![0; 2 * width];

        for (((row_buffer, y_rows), u_rows), v_rows) in (&mut main_row_chunks)
            .zip(&mut main_y_chunks)
            .zip(&mut main_u_windows)
            .zip(&mut main_v_windows)
        {
            let (u_row_1, u_row_2) = u_rows.split_at(chroma_buffer_width);
            let (v_row_1, v_row_2) = v_rows.split_at(chroma_buffer_width);
            let (row_buf_1, row_buf_2) = row_buffer.split_at_mut(width * BPP);
            let (y_row_1, y_row_2) = y_rows.split_at(buffer_width);
            fill_row_fancy_with_2_uv_rows::<BPP>(
                row_buf_1,
                &y_row_1[..width],
                &u_row_1[..chroma_width],
                &u_row_2[..chroma_width],
                &v_row_1[..chroma_width],
                &v_row_2[..chroma_width],
                &mut upsampled,
            );
            fill_row_fancy_with_2_uv_rows::<BPP>(
                row_buf_2,
                &y_row_2[..width],
                &u_row_2[..chroma_width],
                &u_row_1[..chroma_width],
                &v_row_2[..chroma_width],
                &v_row_1[..chroma_width],
                &mut upsampled,
            );
        }
    }

    let final_row_buffer = main_row_chunks.into_remainder();

    // if the image has even height there will be one final row with only one u/v row matching it
    if !final_row_buffer.is_empty() {
        let final_y_row = main_y_chunks.remainder();

        let chroma_height = height.div_ceil(2);
        let start_chroma_index = (chroma_height - 1) * chroma_buffer_width;

        let final_u_row = &u_buffer[start_chroma_index..];
        let final_v_row = &v_buffer[start_chroma_index..];
        fill_row_fancy_with_1_uv_row::<BPP>(
            final_row_buffer,
            &final_y_row[..width],
            &final_u_row[..chroma_width],
            &final_v_row[..chroma_width],
        );
    }
}

/// Fills a row with the fancy interpolation as detailed
fn fill_row_fancy_with_2_uv_rows<const BPP: usize>(
    row_buffer: &mut [u8],
    y_row: &[u8],
    u_row_1: &[u8],
    u_row_2: &[u8],
    v_row_1: &[u8],
    v_row_2: &[u8],
    upsampled: &mut [u8],
) {
    let (u_upsampled, v_upsampled) = upsampled.split_at_mut(y_row.len());
    upsample_chroma_row(u_upsampled, u_row_1, u_row_2);
    upsample_chroma_row(v_upsampled, v_row_1, v_row_2);
    for (((rgb, &y), &u), &v) in row_buffer
        .chunks_exact_mut(BPP)
        .zip(y_row)
        .zip(u_upsampled.iter())
        .zip(v_upsampled.iter())
    {
        set_pixel(rgb, y, u, v);
    }
}

// `_mm_mulhi_epu16` emulation
//
// Computes `(v as u32 * coeff as u32) >> 8` without widening to 32 bits.
//
// Splitting `coeff` into its high and low bytes gives:
//   (v * coeff) >> 8
// = (v * (coeff & !0xff) + v * (coeff & 0xff)) >> 8
// = v * (coeff >> 8) + ((v * (coeff & 0xff)) >> 8)
//
// For the coefficients used below, all results fit in a `u16` (the largest is below
// 33,000), and they match the non-negative results of the old signed `mulhi_ref` exactly.
#[inline(always)]
fn mulhi(v: u8, coeff: u16) -> u16 {
    u16::from(v) * (coeff >> 8) + ((u16::from(v) * (coeff & 0xff)) >> 8)
}

/// Optimized equivalent of tests::clip_ref, see its docs for details
#[inline(always)]
fn clip(v: u16) -> u8 {
    (v >> 6).min(255) as u8
}

/// Computes the chroma-dependent terms for 16-bit YUV-to-RGB conversion.
///
/// The returned array is [R, G, B].
///
/// The coefficients are libwebp's fixed-point  YUV-to-RGB coefficients.
///
/// Separating the chroma computation lets callers converting multiple pixels that
/// share the same `u` and `v` (chroma) values compute them only once.
#[inline(always)]
fn yuv_chroma(u: u8, v: u8) -> [u16; 3] {
    [
        mulhi(v, 26149),
        mulhi(u, 6419) + mulhi(v, 13320),
        mulhi(u, 33050),
    ]
}

/// Converts one YUV pixel to RGB using only 16-bit unsigned arithmetic and precomputed
/// chroma terms from [`yuv_chroma`].
///
/// This is an exact, vectorization-friendly rewrite of [`yuv_to_r_ref`], [`yuv_to_g_ref`],
/// and [`yuv_to_b_ref`]. Those functions use signed 32-bit intermediates and an arithmetic
/// right shift for clipping, which prevents LLVM from auto-vectorizing the per-pixel loop.
/// Here, every intermediate is a `u16` and negative values are clipped to zero with
/// `saturating_sub` before the shift. The equivalence of the two implementations is checked
/// exhaustively by `yuv_to_rgb_matches_reference` in the tests below.
#[inline(always)]
fn yuv_to_rgb_with_chroma(y: u8, chroma: [u16; 3]) -> [u8; 3] {
    // 19077 is libwebp's fixed-point coefficient for luma.
    // The final result is scaled by 2^6, which is why `clip` shifts right by 6
    // and the offsets below are subtracted before that shift.
    let y = mulhi(y, 19077);
    let [chroma_r, chroma_g, chroma_b] = chroma;

    // Each channel is a non-negative sum minus an offset. If the offset is larger, the
    // reference code produced a negative `i32` that `clip_ref` mapped to zero;
    // `saturating_sub` does the same directly on `u16`. The largest sums are below 52,000,
    // so none of these additions can overflow `u16`.
    [
        clip((y + chroma_r).saturating_sub(14234)),
        clip((y + 8708).saturating_sub(chroma_g)),
        clip((y + chroma_b).saturating_sub(17685)),
    ]
}

/// Converts one YUV pixel to RGB
#[inline(always)]
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    yuv_to_rgb_with_chroma(y, yuv_chroma(u, v))
}

fn upsample_chroma_row(upsampled: &mut [u8], row_1: &[u8], row_2: &[u8]) {
    upsampled[0] = get_fancy_chroma_value(row_1[0], row_1[0], row_2[0], row_2[0]);
    let pairs = (upsampled.len() - 1) / 2;
    for ((pixels, (&a, &b)), (&c, &d)) in upsampled[1..][..2 * pairs]
        .chunks_exact_mut(2)
        .zip(row_1.iter().zip(&row_1[1..]))
        .zip(row_2.iter().zip(&row_2[1..]))
    {
        pixels[0] = get_fancy_chroma_value(a, b, c, d);
        pixels[1] = get_fancy_chroma_value(b, a, d, c);
    }
    if upsampled.len() % 2 == 0 {
        let (a, c) = (row_1[pairs], row_2[pairs]);
        upsampled[2 * pairs + 1] = get_fancy_chroma_value(a, a, c, c);
    }
}

fn fill_row_fancy_with_1_uv_row<const BPP: usize>(
    row_buffer: &mut [u8],
    y_row: &[u8],
    u_row: &[u8],
    v_row: &[u8],
) {
    // doing left pixel first
    {
        let rgb1 = &mut row_buffer[0..3];
        let y_value = y_row[0];

        let u_value = u_row[0];
        let v_value = v_row[0];
        set_pixel(rgb1, y_value, u_value, v_value);
    }

    // two pixels at a time since they share the same u/v value
    let mut main_row_chunks = row_buffer[BPP..].chunks_exact_mut(BPP * 2);
    let mut main_y_row_chunks = y_row[1..].chunks_exact(2);

    for (((rgb, y_val), u_val), v_val) in (&mut main_row_chunks)
        .zip(&mut main_y_row_chunks)
        .zip(u_row.windows(2))
        .zip(v_row.windows(2))
    {
        {
            let rgb1 = &mut rgb[0..3];
            let y_value = y_val[0];
            // first pixel uses the first u/v as the main one
            let u_value = get_fancy_chroma_value(u_val[0], u_val[1], u_val[0], u_val[1]);
            let v_value = get_fancy_chroma_value(v_val[0], v_val[1], v_val[0], v_val[1]);
            set_pixel(rgb1, y_value, u_value, v_value);
        }
        {
            let rgb2 = &mut rgb[BPP..];
            let y_value = y_val[1];
            let u_value = get_fancy_chroma_value(u_val[1], u_val[0], u_val[1], u_val[0]);
            let v_value = get_fancy_chroma_value(v_val[1], v_val[0], v_val[1], v_val[0]);
            set_pixel(rgb2, y_value, u_value, v_value);
        }
    }

    let final_pixel = main_row_chunks.into_remainder();
    let final_y = main_y_row_chunks.remainder();

    if let (rgb, [final_y]) = (final_pixel, final_y) {
        let final_u = *u_row.last().unwrap();
        let final_v = *v_row.last().unwrap();

        set_pixel(rgb, *final_y, final_u, final_v);
    }
}

#[inline]
fn get_fancy_chroma_value(main: u8, secondary1: u8, secondary2: u8, tertiary: u8) -> u8 {
    let val0 = u16::from(main);
    let val1 = u16::from(secondary1);
    let val2 = u16::from(secondary2);
    let val3 = u16::from(tertiary);
    ((9 * val0 + 3 * val1 + 3 * val2 + val3 + 8) / 16) as u8
}

#[inline(always)]
fn set_pixel(rgb: &mut [u8], y: u8, u: u8, v: u8) {
    let [r, g, b] = yuv_to_rgb(y, u, v);
    rgb[0] = r;
    rgb[1] = g;
    rgb[2] = b;
}

#[inline(always)]
fn set_pixel_with_chroma(rgb: &mut [u8], y: u8, chroma: [u16; 3]) {
    let [r, g, b] = yuv_to_rgb_with_chroma(y, chroma);
    rgb[0] = r;
    rgb[1] = g;
    rgb[2] = b;
}

// implements the behavior of `dwebp -nofancy`
pub(crate) fn fill_rgb_buffer_simple<const BPP: usize>(
    buffer: &mut [u8],
    y_buffer: &[u8],
    u_buffer: &[u8],
    v_buffer: &[u8],
    width: usize,
    chroma_width: usize,
    buffer_width: usize,
) {
    let u_row_twice_iter = u_buffer
        .chunks_exact(buffer_width / 2)
        .flat_map(|n| std::iter::repeat(n).take(2));
    let v_row_twice_iter = v_buffer
        .chunks_exact(buffer_width / 2)
        .flat_map(|n| std::iter::repeat(n).take(2));

    for (((row, y_row), u_row), v_row) in buffer
        .chunks_exact_mut(width * BPP)
        .zip(y_buffer.chunks_exact(buffer_width))
        .zip(u_row_twice_iter)
        .zip(v_row_twice_iter)
    {
        fill_rgba_row_simple::<BPP>(
            &y_row[..width],
            &u_row[..chroma_width],
            &v_row[..chroma_width],
            row,
        );
    }
}

fn fill_rgba_row_simple<const BPP: usize>(
    y_vec: &[u8],
    u_vec: &[u8],
    v_vec: &[u8],
    rgba: &mut [u8],
) {
    // Fill 2 pixels per iteration: these pixels share `u` and `v` components
    let mut rgb_chunks = rgba.chunks_exact_mut(BPP * 2);
    let mut y_chunks = y_vec.chunks_exact(2);
    let mut u_iter = u_vec.iter();
    let mut v_iter = v_vec.iter();

    for (((rgb, y), &u), &v) in (&mut rgb_chunks)
        .zip(&mut y_chunks)
        .zip(&mut u_iter)
        .zip(&mut v_iter)
    {
        let chroma = yuv_chroma(u, v);
        let (rgb1, rgb2) = rgb.split_at_mut(BPP);
        set_pixel_with_chroma(&mut rgb1[..3], y[0], chroma);
        set_pixel_with_chroma(&mut rgb2[..3], y[1], chroma);
    }

    let remainder = rgb_chunks.into_remainder();
    if remainder.len() >= 3 {
        if let (Some(&y), Some(&u), Some(&v)) = (
            y_chunks.remainder().iter().next(),
            u_iter.next(),
            v_iter.next(),
        ) {
            set_pixel(remainder, y, u, v);
        }
    }
}

// constants used for yuv -> rgb conversion, using ones from libwebp
const YUV_FIX: i32 = 16;
const YUV_HALF: i32 = 1 << (YUV_FIX - 1);

fn fill_border_padding(plane: &mut [u8], stride: usize, valid_width: usize, valid_height: usize) {
    if valid_width == 0 || valid_height == 0 {
        return;
    }

    if valid_width < stride {
        for row in plane.chunks_exact_mut(stride).take(valid_height) {
            let edge = row[valid_width - 1];
            row[valid_width..].fill(edge);
        }
    }

    let last_row_start = (valid_height - 1) * stride;
    let total_height = plane.len() / stride;
    for y in valid_height..total_height {
        let dst_start = y * stride;
        plane.copy_within(last_row_start..last_row_start + stride, dst_start);
    }
}

/// converts the whole image to yuv data and adds values on the end to make it match the macroblock sizes
/// downscales the u/v data as well so it's half the width and height of the y data
pub(crate) fn convert_image_yuv<const BPP: usize>(
    image_data: &[u8],
    width: u16,
    height: u16,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let width = usize::from(width);
    let height = usize::from(height);
    let mb_width = width.div_ceil(16);
    let mb_height = height.div_ceil(16);
    let y_size = 16 * mb_width * 16 * mb_height;
    let luma_width = 16 * mb_width;
    let chroma_width = 8 * mb_width;
    let chroma_size = 8 * mb_width * 8 * mb_height;
    let mut y_bytes = vec![0u8; y_size];
    let mut u_bytes = vec![0u8; chroma_size];
    let mut v_bytes = vec![0u8; chroma_size];

    if width == 0 || height == 0 {
        return (y_bytes, u_bytes, v_bytes);
    }

    let row_stride = BPP * width;
    let valid_chroma_width = width.div_ceil(2);
    let valid_chroma_height = height.div_ceil(2);

    // Process 2x2 pixel blocks for 4:2:0 chroma downsampling, replicating the last
    // column/row when width or height is odd.
    for cy in 0..valid_chroma_height {
        let y0 = cy * 2;
        let y1 = (y0 + 1).min(height - 1);
        let src_row0 = &image_data[y0 * row_stride..][..row_stride];
        let src_row1 = &image_data[y1 * row_stride..][..row_stride];

        let u_row = &mut u_bytes[cy * chroma_width..][..chroma_width];
        let v_row = &mut v_bytes[cy * chroma_width..][..chroma_width];

        for cx in 0..valid_chroma_width {
            let x0 = cx * 2;
            let x1 = (x0 + 1).min(width - 1);

            let rgb1 = &src_row0[x0 * BPP..][..BPP];
            let rgb2 = &src_row0[x1 * BPP..][..BPP];
            let rgb3 = &src_row1[x0 * BPP..][..BPP];
            let rgb4 = &src_row1[x1 * BPP..][..BPP];

            y_bytes[y0 * luma_width + x0] = rgb_to_y(rgb1);
            if x0 + 1 < width {
                y_bytes[y0 * luma_width + x0 + 1] = rgb_to_y(rgb2);
            }
            if y0 + 1 < height {
                y_bytes[(y0 + 1) * luma_width + x0] = rgb_to_y(rgb3);
                if x0 + 1 < width {
                    y_bytes[(y0 + 1) * luma_width + x0 + 1] = rgb_to_y(rgb4);
                }
            }

            u_row[cx] = rgb_to_u_avg(rgb1, rgb2, rgb3, rgb4);
            v_row[cx] = rgb_to_v_avg(rgb1, rgb2, rgb3, rgb4);
        }
    }

    fill_border_padding(&mut y_bytes, luma_width, width, height);
    fill_border_padding(
        &mut u_bytes,
        chroma_width,
        valid_chroma_width,
        valid_chroma_height,
    );
    fill_border_padding(
        &mut v_bytes,
        chroma_width,
        valid_chroma_width,
        valid_chroma_height,
    );

    (y_bytes, u_bytes, v_bytes)
}

pub(crate) fn convert_image_y<const BPP: usize>(
    image_data: &[u8],
    width: u16,
    height: u16,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let width = usize::from(width);
    let height = usize::from(height);
    let mb_width = width.div_ceil(16);
    let mb_height = height.div_ceil(16);
    let y_size = 16 * mb_width * 16 * mb_height;
    let luma_width = 16 * mb_width;
    let chroma_size = 8 * mb_width * 8 * mb_height;
    let mut y_bytes = vec![0u8; y_size];
    let u_bytes = vec![128u8; chroma_size];
    let v_bytes = vec![128u8; chroma_size];

    if width == 0 || height == 0 {
        return (y_bytes, u_bytes, v_bytes);
    }

    for (image_row, y_row) in image_data
        .chunks_exact(BPP * width)
        .zip(y_bytes.chunks_exact_mut(luma_width))
    {
        for (image_value, y_pixel) in image_row.chunks_exact(BPP).zip(y_row.iter_mut()) {
            let luma = image_value[0];
            *y_pixel = rgb_to_y(&[luma, luma, luma]);
        }
    }

    fill_border_padding(&mut y_bytes, luma_width, width, height);

    (y_bytes, u_bytes, v_bytes)
}

// values come from libwebp
// Y = 0.2568 * R + 0.5041 * G + 0.0979 * B + 16
// U = -0.1482 * R - 0.2910 * G + 0.4392 * B + 128
// V = 0.4392 * R - 0.3678 * G - 0.0714 * B + 128

// this is converted to 16 bit fixed point by multiplying by 2^16
// and shifting back

fn rgb_to_y(rgb: &[u8]) -> u8 {
    let luma = 16839 * i32::from(rgb[0]) + 33059 * i32::from(rgb[1]) + 6420 * i32::from(rgb[2]);
    ((luma + YUV_HALF + (16 << YUV_FIX)) >> YUV_FIX) as u8
}

// get the average of the four surrounding pixels
fn rgb_to_u_avg(rgb1: &[u8], rgb2: &[u8], rgb3: &[u8], rgb4: &[u8]) -> u8 {
    let u1 = rgb_to_u_raw(rgb1);
    let u2 = rgb_to_u_raw(rgb2);
    let u3 = rgb_to_u_raw(rgb3);
    let u4 = rgb_to_u_raw(rgb4);

    ((u1 + u2 + u3 + u4) >> (YUV_FIX + 2)) as u8
}

// get the average of the four surrounding pixels
fn rgb_to_v_avg(rgb1: &[u8], rgb2: &[u8], rgb3: &[u8], rgb4: &[u8]) -> u8 {
    let v1 = rgb_to_v_raw(rgb1);
    let v2 = rgb_to_v_raw(rgb2);
    let v3 = rgb_to_v_raw(rgb3);
    let v4 = rgb_to_v_raw(rgb4);

    ((v1 + v2 + v3 + v4) >> (YUV_FIX + 2)) as u8
}

fn rgb_to_u_raw(rgb: &[u8]) -> i32 {
    -9719 * i32::from(rgb[0]) - 19081 * i32::from(rgb[1])
        + 28800 * i32::from(rgb[2])
        + (128 << YUV_FIX)
}

fn rgb_to_v_raw(rgb: &[u8]) -> i32 {
    28800 * i32::from(rgb[0]) - 24116 * i32::from(rgb[1]) - 4684 * i32::from(rgb[2])
        + (128 << YUV_FIX)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Conversion functions ported from libwebp,
    // used as a reference for our optimized codepath

    /// `_mm_mulhi_epu16` emulation
    fn mulhi_ref(v: u8, coeff: u16) -> i32 {
        ((u32::from(v) * u32::from(coeff)) >> 8) as i32
    }

    /// Based on [src/dsp/yuv.h](https://github.com/webmproject/libwebp/blob/8534f53960befac04c9631e6e50d21dcb42dfeaf/src/dsp/yuv.h#L79)
    /// from the libwebp source.
    /// ```text
    /// const YUV_FIX2: i32 = 6;
    /// const YUV_MASK2: i32 = (256 << YUV_FIX2) - 1;
    /// fn clip(v: i32) -> u8 {
    ///     if (v & !YUV_MASK2) == 0 {
    ///         (v >> YUV_FIX2) as u8
    ///     } else if v < 0 {
    ///         0
    ///     } else {
    ///         255
    ///     }
    /// }
    /// ```
    // Clippy suggests the clamp method, but it seems to optimize worse as of rustc 1.82.0 nightly.
    #[allow(clippy::manual_clamp)]
    fn clip_ref(v: i32) -> u8 {
        const YUV_FIX2: i32 = 6;
        (v >> YUV_FIX2).max(0).min(255) as u8
    }

    fn yuv_to_r_ref(y: u8, v: u8) -> u8 {
        clip_ref(mulhi_ref(y, 19077) + mulhi_ref(v, 26149) - 14234)
    }

    fn yuv_to_g_ref(y: u8, u: u8, v: u8) -> u8 {
        clip_ref(mulhi_ref(y, 19077) - mulhi_ref(u, 6419) - mulhi_ref(v, 13320) + 8708)
    }

    fn yuv_to_b_ref(y: u8, u: u8) -> u8 {
        clip_ref(mulhi_ref(y, 19077) + mulhi_ref(u, 33050) - 17685)
    }

    // End of reference conversion functions

    #[test]
    fn test_fancy_grid() {
        #[rustfmt::skip]
        let y_buffer = [
            77, 162, 202, 185,
            28, 13, 199, 182,
            135, 147, 164, 135, 
            66, 27, 171, 130,
        ];

        #[rustfmt::skip]
        let u_buffer = [
            34, 101, 
            123, 163
        ];

        #[rustfmt::skip]
        let v_buffer = [
            97, 167,
            149, 23,
        ];

        let mut rgb_buffer = [0u8; 16 * 3];
        fill_rgb_buffer_fancy::<3>(&mut rgb_buffer, &y_buffer, &u_buffer, &v_buffer, 4, 4, 4);

        #[rustfmt::skip]
        let upsampled_u_buffer = [
            34, 51, 84, 101,
            56, 71, 101, 117,
            101, 112, 136, 148,
            123, 133, 153, 163,
        ];

        #[rustfmt::skip]
        let upsampled_v_buffer = [
            97, 115, 150, 167,
            110, 115, 126, 131,
            136, 117, 78, 59,
            149, 118, 55, 23,
        ];

        let mut upsampled_rgb_buffer = [0u8; 16 * 3];
        for (((rgb_val, y), u), v) in upsampled_rgb_buffer
            .chunks_exact_mut(3)
            .zip(y_buffer)
            .zip(upsampled_u_buffer)
            .zip(upsampled_v_buffer)
        {
            rgb_val[0] = yuv_to_r_ref(y, v);
            rgb_val[1] = yuv_to_g_ref(y, u, v);
            rgb_val[2] = yuv_to_b_ref(y, u);
        }

        assert_eq!(rgb_buffer, upsampled_rgb_buffer);
    }

    #[test]
    fn yuv_to_rgb_matches_reference() {
        for y in 0..=255 {
            let rs: [u8; 256] = core::array::from_fn(|v| yuv_to_r_ref(y, v as u8));
            for u in 0..=255 {
                let b = yuv_to_b_ref(y, u);
                for v in 0..=255 {
                    let rgb = [rs[usize::from(v)], yuv_to_g_ref(y, u, v), b];
                    assert_eq!(yuv_to_rgb(y, u, v), rgb, "y {y} u {u} v {v}");
                }
            }
        }
    }

    #[test]
    fn fancy_upsampling_edges_and_rgba() {
        for width in 1usize..=9 {
            for height in 1usize..=4 {
                let buffer_width = width.div_ceil(16) * 16;
                let chroma_bw = buffer_width / 2;
                let chroma_h = height.div_ceil(2);
                let y: Vec<u8> = (0..height * buffer_width)
                    .map(|i| ((i * 37 + 11) & 0xff) as u8)
                    .collect();
                let u: Vec<u8> = (0..chroma_h * chroma_bw)
                    .map(|i| ((i * 53 + 29) & 0xff) as u8)
                    .collect();
                let v: Vec<u8> = (0..chroma_h * chroma_bw)
                    .map(|i| ((i * 71 + 43) & 0xff) as u8)
                    .collect();

                let mut rgb = vec![0u8; width * height * 3];
                let mut rgba = vec![0xa5u8; width * height * 4];
                fill_rgb_buffer_fancy::<3>(&mut rgb, &y, &u, &v, width, height, buffer_width);
                fill_rgb_buffer_fancy::<4>(&mut rgba, &y, &u, &v, width, height, buffer_width);

                for row in 0..height {
                    for col in 0..width {
                        let yv = y[row * buffer_width + col];
                        let (r0, r1) = if row == 0 || (row == height - 1 && height % 2 == 0) {
                            (row / 2, row / 2)
                        } else if row % 2 == 1 {
                            (row / 2, row / 2 + 1)
                        } else {
                            (row / 2, row / 2 - 1)
                        };
                        let (c0, c1) = if col == 0 || (col == width - 1 && width % 2 == 0) {
                            (col / 2, col / 2)
                        } else if col % 2 == 1 {
                            (col / 2, col / 2 + 1)
                        } else {
                            (col / 2, col / 2 - 1)
                        };
                        let uv = |plane: &[u8]| {
                            get_fancy_chroma_value(
                                plane[r0 * chroma_bw + c0],
                                plane[r0 * chroma_bw + c1],
                                plane[r1 * chroma_bw + c0],
                                plane[r1 * chroma_bw + c1],
                            )
                        };
                        let (uu, vv) = (uv(&u), uv(&v));
                        let expected = [
                            yuv_to_r_ref(yv, vv),
                            yuv_to_g_ref(yv, uu, vv),
                            yuv_to_b_ref(yv, uu),
                        ];
                        let p = row * width + col;
                        assert_eq!(
                            rgb[p * 3..p * 3 + 3],
                            expected,
                            "{width}x{height} ({col},{row})"
                        );
                        assert_eq!(
                            rgba[p * 4..p * 4 + 3],
                            expected,
                            "{width}x{height} ({col},{row})"
                        );
                        assert_eq!(rgba[p * 4 + 3], 0xa5, "alpha clobbered");
                    }
                }
            }
        }
    }

    #[test]
    fn test_yuv_conversions() {
        let (y, u, v) = (203, 40, 42);

        assert_eq!(yuv_to_r_ref(y, v), 80);
        assert_eq!(yuv_to_g_ref(y, u, v), 255);
        assert_eq!(yuv_to_b_ref(y, u), 40);
    }

    #[test]
    fn convert_image_y_matches_bt601_rgb_grayscale() {
        let l8: Vec<u8> = (0..=255u8).collect();
        let la8: Vec<u8> = l8.iter().flat_map(|&l| [l, 180u8]).collect();
        let rgb8: Vec<u8> = l8.iter().flat_map(|&l| [l, l, l]).collect();

        let expected = convert_image_yuv::<3>(&rgb8, 16, 16);
        assert_eq!(convert_image_y::<1>(&l8, 16, 16), expected);
        assert_eq!(convert_image_y::<2>(&la8, 16, 16), expected);
        assert!(expected.1.iter().all(|&u| u == 128));
        assert!(expected.2.iter().all(|&v| v == 128));
    }

    #[test]
    fn lossy_l8_and_la8_roundtrip_accurate_and_neutral() {
        // Test solid dark-gray (20) and near-white (240) plus semi-transparent La8.
        // Without BT.601 studio-range scaling, 20 decodes to ~4 and 240 clips to 255;
        // without U=V=128, gray pixels shift green.
        for &luma in &[20u8, 128u8, 240u8] {
            let l8 = vec![luma; 16 * 16];
            let mut out = Vec::new();
            let mut enc = crate::WebPEncoder::new(&mut out);
            enc.set_params(crate::EncoderParams {
                use_lossy: true,
                lossy_quality: 95,
                ..Default::default()
            });
            enc.encode(&l8, 16, 16, crate::ColorType::L8).unwrap();

            let decoded = webp::Decoder::new(&out).decode().unwrap();
            for px in decoded.chunks_exact(3) {
                assert!(
                    px[0].abs_diff(luma) <= 2 && px[0] == px[1] && px[1] == px[2],
                    "L8 luma={luma} decoded as {px:?}"
                );
            }

            let la8: Vec<u8> = (0..16 * 16).flat_map(|i| [luma, (i % 256) as u8]).collect();
            let mut out_a = Vec::new();
            let mut enc_a = crate::WebPEncoder::new(&mut out_a);
            enc_a.set_params(crate::EncoderParams {
                use_lossy: true,
                lossy_quality: 95,
                ..Default::default()
            });
            enc_a.encode(&la8, 16, 16, crate::ColorType::La8).unwrap();

            let decoded_a = webp::Decoder::new(&out_a).decode().unwrap();
            for (i, px) in decoded_a.chunks_exact(4).enumerate() {
                assert!(
                    px[0].abs_diff(luma) <= 2 && px[0] == px[1] && px[1] == px[2],
                    "La8 luma={luma} decoded as {px:?}"
                );
                assert_eq!(px[3], (i % 256) as u8);
            }
        }
    }

    #[test]
    fn lossy_odd_and_non_multiple_of_16_dimensions_roundtrip() {
        for &(w, h) in &[(1u32, 1u32), (1, 17), (17, 1), (5, 7), (17, 17)] {
            let rgb = [240u8, 60, 180];
            let mut img = Vec::with_capacity((w * h * 3) as usize);
            for _ in 0..(w * h) {
                img.extend_from_slice(&rgb);
            }

            let mut encoded = Vec::new();
            let mut encoder = crate::WebPEncoder::new(&mut encoded);
            encoder.set_params(crate::EncoderParams {
                use_lossy: true,
                lossy_quality: 95,
                ..Default::default()
            });
            encoder.encode(&img, w, h, crate::ColorType::Rgb8).unwrap();

            let decoded = webp::Decoder::new(&encoded).decode().unwrap();
            for (i, px) in decoded.chunks_exact(3).enumerate() {
                assert!(
                    px[0].abs_diff(rgb[0]) <= 4
                        && px[1].abs_diff(rgb[1]) <= 4
                        && px[2].abs_diff(rgb[2]) <= 4,
                    "{w}x{h} pixel {i} decoded as {px:?}, expected ~{rgb:?}"
                );
            }
        }
    }

    #[test]
    fn convert_image_edge_replicates_partial_macroblocks() {
        // Distinct pixel values at every (x, y) in 3x5 verify odd-edge computation and
        // border replication of the rightmost column and bottommost row.
        let px = |x: u8, y: u8| [40 + x * 60, 30 + y * 40, 200 - x * 30];
        let mut rgb = Vec::with_capacity(3 * 5 * 3);
        for y in 0..5u8 {
            for x in 0..3u8 {
                rgb.extend_from_slice(&px(x, y));
            }
        }
        let (y, u, v) = convert_image_yuv::<3>(&rgb, 3, 5);
        for row in 0..5 {
            let edge = rgb_to_y(&px(2, row as u8));
            assert_eq!(y[row * 16 + 2], edge);
            assert!(y[row * 16 + 3..row * 16 + 16].iter().all(|&p| p == edge));
        }
        for row in 5..16 {
            assert_eq!(&y[row * 16..row * 16 + 16], &y[4 * 16..4 * 16 + 16]);
        }
        for cy in 0..3 {
            let y0 = (cy * 2) as u8;
            let y1 = (y0 + 1).min(4);
            let p0 = px(2, y0);
            let p1 = px(2, y1);
            let ue = rgb_to_u_avg(&p0, &p0, &p1, &p1);
            let ve = rgb_to_v_avg(&p0, &p0, &p1, &p1);
            assert_eq!(u[cy * 8 + 1], ue);
            assert_eq!(v[cy * 8 + 1], ve);
            assert!(u[cy * 8 + 2..cy * 8 + 8].iter().all(|&p| p == ue));
            assert!(v[cy * 8 + 2..cy * 8 + 8].iter().all(|&p| p == ve));
        }
        for cy in 3..8 {
            assert_eq!(&u[cy * 8..cy * 8 + 8], &u[2 * 8..2 * 8 + 8]);
            assert_eq!(&v[cy * 8..cy * 8 + 8], &v[2 * 8..2 * 8 + 8]);
        }

        let (yl, _, _) = convert_image_y::<1>(&[200u8; 5 * 7], 5, 7);
        assert_ne!(yl[0], 0);
        assert!(yl.iter().all(|&p| p == yl[0]));
    }
}
