//! Encoding of WebP images.
use std::io::{self, Write};

use quick_error::quick_error;

use crate::{
    lossless::{encode_frame_lossless, EncoderParams},
    lossy::encoder::encode_frame_lossy,
    LoopCount,
};

/// Color type of the image.
///
/// Note that the WebP format doesn't have a concept of color type. All images are encoded as RGBA
/// and some decoders may treat them as such. This enum is used to indicate the color type of the
/// input data provided to the encoder, which can help improve compression ratio.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ColorType {
    /// Opaque image with a single luminance byte per pixel.
    L8,
    /// Image with a luminance and alpha byte per pixel.
    La8,
    /// Opaque image with a red, green, and blue byte per pixel.
    Rgb8,
    /// Image with a red, green, blue, and alpha byte per pixel.
    Rgba8,
}

impl ColorType {
    fn has_alpha(self) -> bool {
        self == ColorType::La8 || self == ColorType::Rgba8
    }

    fn bytes_per_pixel(self) -> usize {
        match self {
            ColorType::L8 => 1,
            ColorType::La8 => 2,
            ColorType::Rgb8 => 3,
            ColorType::Rgba8 => 4,
        }
    }
}

quick_error! {
    /// Error that can occur during encoding.
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum EncodingError {
        /// An IO error occurred.
        IoError(err: io::Error) {
            from()
            display("IO error: {}", err)
            source(err)
        }

        /// The image dimensions are not allowed by the WebP format.
        InvalidDimensions {
            display("Invalid dimensions")
        }

        /// An animation was finished without any frames.
        NoFrames {
            display("No frames")
        }

        /// The image is larger than the 4 GiB a WebP file can hold.
        TooLarge {
            display("Image too large for a WebP file")
        }
    }
}

/// Encodes the alpha part of the image data losslessly.
/// Used for lossy images that include transparency.
///
/// # Panics
///
/// Panics if the image data is not of the indicated dimensions.
fn encode_alpha_lossless<W: Write>(
    mut writer: W,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
) -> Result<(), EncodingError> {
    let bytes_per_pixel = match color {
        ColorType::La8 => 2,
        ColorType::Rgba8 => 4,
        _ => unreachable!(),
    };
    if width == 0 || width > 16384 || height == 0 || height > 16384 {
        return Err(EncodingError::InvalidDimensions);
    }

    let preprocessing = 0u8;
    let filtering_method = 0u8;
    // 0 is raw alpha data
    // 1 is using the lossless format to encode alpha data
    let compression_method = 1u8;

    let initial_byte = preprocessing << 4 | filtering_method << 2 | compression_method;

    writer.write_all(&[initial_byte])?;

    // uncompressed raw alpha data
    let alpha_data: Vec<u8> = data
        .iter()
        .skip(bytes_per_pixel - 1)
        .step_by(bytes_per_pixel)
        .copied()
        .collect();

    debug_assert_eq!(alpha_data.len(), (width * height) as usize);

    encode_frame_lossless(
        writer,
        &alpha_data,
        width,
        height,
        ColorType::L8,
        EncoderParams::default(),
        true,
    )?;

    Ok(())
}

const fn chunk_size(inner_bytes: usize) -> u32 {
    if inner_bytes % 2 == 1 {
        (inner_bytes + 1) as u32 + 8
    } else {
        inner_bytes as u32 + 8
    }
}

fn write_chunk<W: Write>(mut w: W, name: &[u8], data: &[u8]) -> io::Result<()> {
    debug_assert!(name.len() == 4);

    w.write_all(name)?;
    w.write_all(&(data.len() as u32).to_le_bytes())?;
    w.write_all(data)?;
    if data.len() % 2 == 1 {
        w.write_all(&[0])?;
    }
    Ok(())
}

/// WebP Encoder.
pub struct WebPEncoder<W> {
    writer: W,
    icc_profile: Vec<u8>,
    exif_metadata: Vec<u8>,
    xmp_metadata: Vec<u8>,
    params: EncoderParams,
}

impl<W: Write> WebPEncoder<W> {
    /// Create a new encoder that writes its output to `w`.
    pub fn new(w: W) -> Self {
        Self {
            writer: w,
            icc_profile: Vec::new(),
            exif_metadata: Vec::new(),
            xmp_metadata: Vec::new(),
            params: EncoderParams::default(),
        }
    }

    /// Set the ICC profile to use for the image.
    pub fn set_icc_profile(&mut self, icc_profile: Vec<u8>) {
        self.icc_profile = icc_profile;
    }

    /// Set the EXIF metadata to use for the image.
    pub fn set_exif_metadata(&mut self, exif_metadata: Vec<u8>) {
        self.exif_metadata = exif_metadata;
    }

    /// Set the XMP metadata to use for the image.
    pub fn set_xmp_metadata(&mut self, xmp_metadata: Vec<u8>) {
        self.xmp_metadata = xmp_metadata;
    }

    /// Set the `EncoderParams` to use.
    pub fn set_params(&mut self, params: EncoderParams) {
        self.params = params;
    }

    /// Encode image data with the indicated color type.
    ///
    /// # Panics
    ///
    /// Panics if the image data is not of the indicated dimensions.
    pub fn encode(
        mut self,
        data: &[u8],
        width: u32,
        height: u32,
        color: ColorType,
    ) -> Result<(), EncodingError> {
        let image = encode_image_chunks(data, width, height, color, &self.params)?;

        // If the image has no metadata and isn't lossy with alpha,
        // it can be encoded with the "simple" WebP container format.
        let lossy_with_alpha = self.params.use_lossy && color.has_alpha();
        let use_simple_container = self.icc_profile.is_empty()
            && self.exif_metadata.is_empty()
            && self.xmp_metadata.is_empty()
            && !lossy_with_alpha;

        if use_simple_container {
            self.writer.write_all(b"RIFF")?;
            self.writer
                .write_all(&(image.len() as u32 + 4).to_le_bytes())?;
            self.writer.write_all(b"WEBP")?;
            self.writer.write_all(&image)?;
        } else {
            let mut total_bytes = 22 + image.len() as u32;
            if !self.icc_profile.is_empty() {
                total_bytes += chunk_size(self.icc_profile.len());
            }
            if !self.exif_metadata.is_empty() {
                total_bytes += chunk_size(self.exif_metadata.len());
            }
            if !self.xmp_metadata.is_empty() {
                total_bytes += chunk_size(self.xmp_metadata.len());
            }

            let flags = extended_flags(
                color,
                &self.icc_profile,
                &self.exif_metadata,
                &self.xmp_metadata,
            );

            self.writer.write_all(b"RIFF")?;
            self.writer.write_all(&total_bytes.to_le_bytes())?;
            self.writer.write_all(b"WEBP")?;

            write_vp8x(&mut self.writer, flags, width, height)?;

            if !self.icc_profile.is_empty() {
                write_chunk(&mut self.writer, b"ICCP", &self.icc_profile)?;
            }

            self.writer.write_all(&image)?;

            if !self.exif_metadata.is_empty() {
                write_chunk(&mut self.writer, b"EXIF", &self.exif_metadata)?;
            }

            if !self.xmp_metadata.is_empty() {
                write_chunk(&mut self.writer, b"XMP ", &self.xmp_metadata)?;
            }
        }

        Ok(())
    }
}

/// Encodes `data` as the chunks of one image: a `VP8L` chunk, or for lossy
/// encoding a `VP8 ` chunk, preceded by an `ALPH` chunk when `color` has alpha.
///
/// # Panics
///
/// Panics if the image data is not of the indicated dimensions.
fn encode_image_chunks(
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    params: &EncoderParams,
) -> Result<Vec<u8>, EncodingError> {
    let mut chunks = Vec::new();
    let mut frame = Vec::new();
    if params.use_lossy {
        if color.has_alpha() {
            let mut alpha = Vec::new();
            encode_alpha_lossless(&mut alpha, data, width, height, color)?;
            write_chunk(&mut chunks, b"ALPH", &alpha)?;
        }
        encode_frame_lossy(&mut frame, data, width, height, color, params.lossy_quality)?;
        write_chunk(&mut chunks, b"VP8 ", &frame)?;
    } else {
        encode_frame_lossless(
            &mut frame,
            data,
            width,
            height,
            color,
            params.clone(),
            false,
        )?;
        write_chunk(&mut chunks, b"VP8L", &frame)?;
    }
    Ok(chunks)
}

/// The flags of a `VP8X` chunk for an image of `color` with the given metadata.
fn extended_flags(color: ColorType, icc_profile: &[u8], exif: &[u8], xmp: &[u8]) -> u8 {
    let mut flags = 0;
    if !xmp.is_empty() {
        flags |= 1 << 2;
    }
    if !exif.is_empty() {
        flags |= 1 << 3;
    }
    if color.has_alpha() {
        flags |= 1 << 4;
    }
    if !icc_profile.is_empty() {
        flags |= 1 << 5;
    }
    flags
}

/// Writes a `VP8X` chunk with `flags` for a canvas of `width` x `height`.
fn write_vp8x<W: Write>(w: W, flags: u8, width: u32, height: u32) -> io::Result<()> {
    let mut vp8x = vec![flags, 0, 0, 0]; // flags, then 3 reserved bytes
    vp8x.extend_from_slice(&(width - 1).to_le_bytes()[..3]); // canvas width
    vp8x.extend_from_slice(&(height - 1).to_le_bytes()[..3]); // canvas height
    write_chunk(w, b"VP8X", &vp8x)
}

/// The largest frame duration, in milliseconds, that WebP can store.
const MAX_FRAME_DURATION: u32 = 0xFF_FFFF;

/// Encoder for animated WebP images.
///
/// Frames are added one at a time with [`add_frame`](Self::add_frame), each
/// covering the whole canvas, and the file is written by
/// [`finish`](Self::finish). Every frame after the first is stored as only the
/// rectangle that changed since the frame before it; the rest of the canvas
/// keeps the frame before. With alpha, when every changed pixel is opaque, the
/// unchanged pixels are also tried as transparent pixels blended onto the frame
/// before, and the smaller encoding is kept. Blending over alpha 0 and 255 is
/// exact, so lossless frames stay lossless.
///
/// The background color is transparent black.
pub struct AnimationEncoder<W> {
    writer: W,
    width: u32,
    height: u32,
    color: ColorType,
    params: EncoderParams,
    loop_count: LoopCount,
    icc_profile: Vec<u8>,
    exif_metadata: Vec<u8>,
    xmp_metadata: Vec<u8>,
    /// The `ANMF` chunks of the frames added so far.
    frames: Vec<u8>,
    /// The pixels of the last frame added.
    previous: Option<Vec<u8>>,
}

impl<W: Write> AnimationEncoder<W> {
    /// Create a new encoder for an animation of `width` x `height` frames of
    /// `color` that writes its output to `w`.
    ///
    /// The animation loops forever unless [`set_loop_count`](Self::set_loop_count)
    /// says otherwise.
    pub fn new(w: W, width: u32, height: u32, color: ColorType) -> Result<Self, EncodingError> {
        if width == 0 || width > 16384 || height == 0 || height > 16384 {
            return Err(EncodingError::InvalidDimensions);
        }
        Ok(Self {
            writer: w,
            width,
            height,
            color,
            params: EncoderParams::default(),
            loop_count: LoopCount::Forever,
            icc_profile: Vec::new(),
            exif_metadata: Vec::new(),
            xmp_metadata: Vec::new(),
            frames: Vec::new(),
            previous: None,
        })
    }

    /// Set how often the animation plays.
    pub fn set_loop_count(&mut self, loop_count: LoopCount) {
        self.loop_count = loop_count;
    }

    /// Set the ICC profile to use for the animation.
    pub fn set_icc_profile(&mut self, icc_profile: Vec<u8>) {
        self.icc_profile = icc_profile;
    }

    /// Set the EXIF metadata to use for the animation.
    pub fn set_exif_metadata(&mut self, exif_metadata: Vec<u8>) {
        self.exif_metadata = exif_metadata;
    }

    /// Set the XMP metadata to use for the animation.
    pub fn set_xmp_metadata(&mut self, xmp_metadata: Vec<u8>) {
        self.xmp_metadata = xmp_metadata;
    }

    /// Set the `EncoderParams` to use for the frames added after this call.
    pub fn set_params(&mut self, params: EncoderParams) {
        self.params = params;
    }

    /// Add a frame covering the whole canvas, shown for `duration_ms`
    /// milliseconds.
    ///
    /// Durations above 16777215 ms, the most WebP can store, are capped.
    ///
    /// # Panics
    ///
    /// Panics if the frame data is not of the dimensions and color type of the
    /// animation.
    pub fn add_frame(&mut self, data: &[u8], duration_ms: u32) -> Result<(), EncodingError> {
        let channels = self.color.bytes_per_pixel();
        let (width, height) = (self.width as usize, self.height as usize);
        assert_eq!(
            data.len(),
            width * height * channels,
            "frame data does not match the animation's dimensions and color type"
        );

        let canvas = Area {
            x: 0,
            y: 0,
            width,
            height,
        };
        let previous = self.previous.as_deref();
        let area = previous.map_or(canvas, |p| changed_area(p, data, width, channels));
        let pixels = area.crop(data, width, channels);
        let (area_width, area_height) = (area.width as u32, area.height as u32);
        let mut image =
            encode_image_chunks(&pixels, area_width, area_height, self.color, &self.params)?;
        let mut blend = false;

        // where the frame before shows through, transparent pixels may
        // compress better than the pixels themselves
        if let Some(blended) = previous.filter(|_| self.color.has_alpha()).and_then(|p| {
            transparent_where_unchanged(&pixels, &area.crop(p, width, channels), channels)
        }) {
            let blended_image =
                encode_image_chunks(&blended, area_width, area_height, self.color, &self.params)?;
            if blended_image.len() < image.len() {
                (image, blend) = (blended_image, true);
            }
        }

        // offsets are stored halved, sizes minus one
        let mut anmf = Vec::with_capacity(16 + image.len());
        anmf.extend_from_slice(&(area.x as u32 / 2).to_le_bytes()[..3]);
        anmf.extend_from_slice(&(area.y as u32 / 2).to_le_bytes()[..3]);
        anmf.extend_from_slice(&(area_width - 1).to_le_bytes()[..3]);
        anmf.extend_from_slice(&(area_height - 1).to_le_bytes()[..3]);
        anmf.extend_from_slice(&duration_ms.min(MAX_FRAME_DURATION).to_le_bytes()[..3]);
        // never dispose, so the next frame builds on this one; bit 1 set means
        // the area is replaced instead of blended onto the canvas
        anmf.push(if blend { 0 } else { 1 << 1 });
        anmf.extend_from_slice(&image);
        write_chunk(&mut self.frames, b"ANMF", &anmf)?;

        self.previous = Some(data.to_vec());
        Ok(())
    }

    /// Write the animation.
    ///
    /// Fails with [`EncodingError::NoFrames`] if no frame was added, and with
    /// [`EncodingError::TooLarge`] if the animation does not fit the 4 GiB a
    /// WebP file can hold.
    pub fn finish(mut self) -> Result<(), EncodingError> {
        if self.previous.is_none() {
            return Err(EncodingError::NoFrames);
        }

        let mut body = Vec::new();
        let flags = 1 << 1 // animation
            | extended_flags(
                self.color,
                &self.icc_profile,
                &self.exif_metadata,
                &self.xmp_metadata,
            );
        write_vp8x(&mut body, flags, self.width, self.height)?;
        if !self.icc_profile.is_empty() {
            write_chunk(&mut body, b"ICCP", &self.icc_profile)?;
        }

        // a transparent background, then the loop count, 0 meaning forever
        let loop_count = match self.loop_count {
            LoopCount::Forever => 0,
            LoopCount::Times(n) => n.get(),
        };
        let mut anim = vec![0; 4];
        anim.extend_from_slice(&loop_count.to_le_bytes());
        write_chunk(&mut body, b"ANIM", &anim)?;

        body.append(&mut self.frames);
        if !self.exif_metadata.is_empty() {
            write_chunk(&mut body, b"EXIF", &self.exif_metadata)?;
        }
        if !self.xmp_metadata.is_empty() {
            write_chunk(&mut body, b"XMP ", &self.xmp_metadata)?;
        }

        // the RIFF size counts "WEBP" and everything after it
        let riff_size = u32::try_from(body.len() + 4).map_err(|_| EncodingError::TooLarge)?;
        self.writer.write_all(b"RIFF")?;
        self.writer.write_all(&riff_size.to_le_bytes())?;
        self.writer.write_all(b"WEBP")?;
        self.writer.write_all(&body)?;
        Ok(())
    }
}

/// A rectangle of the canvas, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Area {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl Area {
    /// The pixels of this area in `data`, an image `stride` pixels wide.
    fn crop(self, data: &[u8], stride: usize, channels: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.width * self.height * channels);
        for row in data
            .chunks_exact(stride * channels)
            .skip(self.y)
            .take(self.height)
        {
            out.extend_from_slice(&row[self.x * channels..(self.x + self.width) * channels]);
        }
        out
    }
}

/// The smallest area holding every pixel that differs between `previous` and
/// `current`, both `width` pixels wide, its corner moved to even coordinates
/// since WebP stores frame offsets halved.
///
/// When nothing changed this is the top left pixel, as a frame can't be empty.
fn changed_area(previous: &[u8], current: &[u8], width: usize, channels: usize) -> Area {
    let (mut left, mut top, mut right, mut bottom) = (usize::MAX, usize::MAX, 0, 0);
    let rows = previous
        .chunks_exact(width * channels)
        .zip(current.chunks_exact(width * channels));
    for (y, (a, b)) in rows.enumerate() {
        if a == b {
            continue;
        }
        let changed = |(x, (p, c)): (usize, (&[u8], &[u8]))| (p != c).then_some(x);
        let mut pixels = a
            .chunks_exact(channels)
            .zip(b.chunks_exact(channels))
            .enumerate();
        let first = pixels.find_map(changed).unwrap_or(0);
        let last = pixels.rev().find_map(changed).unwrap_or(first);
        (left, right) = (left.min(first), right.max(last + 1));
        (top, bottom) = (top.min(y), y + 1);
    }
    if top == usize::MAX {
        return Area {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        };
    }
    let (x, y) = (left & !1, top & !1);
    Area {
        x,
        y,
        width: right - x,
        height: bottom - y,
    }
}

/// `current` with every pixel equal to the one in `previous` made fully
/// transparent, so that blending it onto `previous` gives `current` again.
///
/// `None` when a changed pixel is not fully opaque, as blending would mix it
/// with the pixel below.
fn transparent_where_unchanged(
    current: &[u8],
    previous: &[u8],
    channels: usize,
) -> Option<Vec<u8>> {
    let mut out = current.to_vec();
    for (pixel, below) in out
        .chunks_exact_mut(channels)
        .zip(previous.chunks_exact(channels))
    {
        if pixel == below {
            pixel.fill(0);
        } else if pixel[channels - 1] != u8::MAX {
            return None;
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use rand::RngCore;

    use super::*;

    #[test]
    fn write_webp() {
        let mut img = vec![0; 256 * 256 * 4];
        rand::thread_rng().fill_bytes(&mut img);

        let mut output = Vec::new();
        WebPEncoder::new(&mut output)
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();

        let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(output)).unwrap();
        let mut img2 = vec![0; 256 * 256 * 4];
        decoder.read_image(&mut img2).unwrap();
        assert_eq!(img, img2);
    }

    #[test]
    fn write_webp_exif() {
        let mut img = vec![0; 256 * 256 * 3];
        rand::thread_rng().fill_bytes(&mut img);

        let mut exif = vec![0; 10];
        rand::thread_rng().fill_bytes(&mut exif);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_exif_metadata(exif.clone());
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgb8)
            .unwrap();

        let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(output)).unwrap();

        let mut img2 = vec![0; 256 * 256 * 3];
        decoder.read_image(&mut img2).unwrap();
        assert_eq!(img, img2);

        let exif2 = decoder.exif_metadata().unwrap();
        assert_eq!(Some(exif), exif2);
    }

    /// Decode every remaining frame of `decoder` with its duration.
    fn decode_frames<R: std::io::BufRead + std::io::Seek>(
        decoder: &mut crate::WebPDecoder<R>,
    ) -> Vec<(Vec<u8>, u32)> {
        let size = decoder.output_buffer_size().unwrap();
        (0..decoder.num_frames())
            .map(|_| {
                let mut frame = vec![0; size];
                let duration = decoder.read_frame(&mut frame).unwrap();
                (frame, duration)
            })
            .collect()
    }

    #[test]
    fn an_animation_survives_a_round_trip() {
        let data = std::fs::read("tests/images/animated/random_lossless.webp").unwrap();
        let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(data)).unwrap();
        let frames = decode_frames(&mut decoder);
        assert!(frames.len() > 1);
        let (width, height) = decoder.dimensions();
        let color = if decoder.has_alpha() {
            ColorType::Rgba8
        } else {
            ColorType::Rgb8
        };

        let mut output = Vec::new();
        let mut encoder = AnimationEncoder::new(&mut output, width, height, color).unwrap();
        let three = LoopCount::Times(std::num::NonZeroU16::new(3).unwrap());
        encoder.set_loop_count(three);
        for (frame, duration) in &frames {
            encoder.add_frame(frame, *duration).unwrap();
        }
        encoder.finish().unwrap();

        let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(output)).unwrap();
        let decoded = decode_frames(&mut decoder);
        assert_eq!(decoder.dimensions(), (width, height));
        assert!(decoder.is_animated());
        assert_eq!(decoder.loop_count(), three);
        assert_eq!(decoded, frames);
    }

    #[test]
    fn opaque_changes_are_blended_onto_the_frame_before() {
        // a gradient, then the same with a diagonal of opaque white pixels
        let first: Vec<u8> = (0..64 * 64)
            .flat_map(|i| [(i % 64 * 4) as u8, (i / 64 * 4) as u8, 128, 200])
            .collect();
        let mut second = first.clone();
        for i in 0..64 {
            second[(i * 64 + i) * 4..][..4].copy_from_slice(&[255; 4]);
        }

        let mut output = Vec::new();
        let mut encoder = AnimationEncoder::new(&mut output, 64, 64, ColorType::Rgba8).unwrap();
        encoder.add_frame(&first, 100).unwrap();
        encoder.add_frame(&second, u32::MAX).unwrap();
        encoder.finish().unwrap();

        let anmf: Vec<usize> = (0..output.len() - 4)
            .filter(|&i| &output[i..i + 4] == b"ANMF")
            .collect();
        // the flags follow the chunk header and five 24-bit fields
        assert_eq!(output[anmf[1] + 8 + 15], 0, "the second frame is blended");

        let libwebp = webp::AnimDecoder::new(&output).decode().unwrap();
        assert_eq!(libwebp.len(), 2);
        assert_eq!(libwebp.get_frame(0).unwrap().get_image(), first);
        assert_eq!(libwebp.get_frame(1).unwrap().get_image(), second);

        let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(output)).unwrap();
        let decoded = decode_frames(&mut decoder);
        assert_eq!(decoder.loop_count(), LoopCount::Forever);
        assert_eq!(
            decoded,
            [(first, 100), (second, MAX_FRAME_DURATION)].to_vec()
        );
    }

    #[test]
    fn the_changed_area_starts_at_even_coordinates() {
        let previous = vec![0_u8; 8 * 6];
        let mut current = previous.clone();
        current[3 * 8 + 3] = 1;
        current[4 * 8 + 5] = 1;
        let area = |x, y, width, height| Area {
            x,
            y,
            width,
            height,
        };
        assert_eq!(changed_area(&previous, &current, 8, 1), area(2, 2, 4, 3));
        assert_eq!(changed_area(&previous, &previous, 8, 1), area(0, 0, 1, 1));
    }

    #[test]
    fn an_animation_needs_a_frame() {
        let encoder = AnimationEncoder::new(Vec::new(), 1, 1, ColorType::L8).unwrap();
        assert!(matches!(encoder.finish(), Err(EncodingError::NoFrames)));
    }

    #[test]
    fn roundtrip_libwebp() {
        roundtrip_libwebp_params(EncoderParams::default());
        roundtrip_libwebp_params(EncoderParams {
            use_predictor_transform: false,
            ..Default::default()
        });
    }

    fn roundtrip_libwebp_params(params: EncoderParams) {
        println!("Testing {params:?}");

        let mut img = vec![0; 256 * 256 * 4];
        rand::thread_rng().fill_bytes(&mut img);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder
            .encode(&img[..256 * 256 * 3], 256, 256, crate::ColorType::Rgb8)
            .unwrap();
        let decoded = webp::Decoder::new(&output).decode().unwrap();
        assert_eq!(img[..256 * 256 * 3], *decoded);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        let decoded = webp::Decoder::new(&output).decode().unwrap();
        assert_eq!(img, *decoded);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder.set_icc_profile(vec![0; 10]);
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        let decoded = webp::Decoder::new(&output).decode().unwrap();
        assert_eq!(img, *decoded);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder.set_exif_metadata(vec![0; 10]);
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        let decoded = webp::Decoder::new(&output).decode().unwrap();
        assert_eq!(img, *decoded);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params);
        encoder.set_xmp_metadata(vec![0; 7]);
        encoder.set_icc_profile(vec![0; 8]);
        encoder.set_icc_profile(vec![0; 9]);
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        let decoded = webp::Decoder::new(&output).decode().unwrap();
        assert_eq!(img, *decoded);
    }
}
