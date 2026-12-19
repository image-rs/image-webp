use std::io::{self, Write};
use std::slice::ChunksExact;

use crate::{ColorType, EncodingError};
use huffman::{write_huffman_tree, write_single_entry_huffman_tree};

mod huffman;

struct BitWriter<W> {
    writer: W,
    buffer: u64,
    nbits: u8,
}

impl<W: Write> BitWriter<W> {
    #[inline(always)]
    fn write_bits(&mut self, bits: u64, nbits: u8) -> io::Result<()> {
        debug_assert!(nbits <= 64);

        self.buffer |= bits << self.nbits;
        self.nbits += nbits;

        if self.nbits >= 64 {
            self.write_bits_cold(bits, nbits)?;
        }
        debug_assert!(self.nbits < 64);
        Ok(())
    }

    #[inline(never)]
    fn write_bits_cold(&mut self, bits: u64, nbits: u8) -> io::Result<()> {
        self.writer.write_all(&self.buffer.to_le_bytes())?;
        self.nbits -= 64;
        self.buffer = bits.checked_shr(u32::from(nbits - self.nbits)).unwrap_or(0);
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.nbits % 8 != 0 {
            self.write_bits(0, 8 - self.nbits % 8)?;
        }
        if self.nbits > 0 {
            self.writer
                .write_all(&self.buffer.to_le_bytes()[..self.nbits as usize / 8])
                .unwrap();
            self.buffer = 0;
            self.nbits = 0;
        }
        Ok(())
    }
}

const fn length_to_symbol(len: u16) -> (u16, u8) {
    let len = len - 1;
    let highest_bit = len.ilog2() as u16;
    let second_highest_bit = (len >> (highest_bit - 1)) & 1;
    let extra_bits = highest_bit - 1;
    let symbol = 2 * highest_bit + second_highest_bit;
    (symbol, extra_bits as u8)
}

#[inline(always)]
fn count_run(
    pixel: &[u8],
    it: &mut std::iter::Peekable<ChunksExact<u8>>,
    frequencies1: &mut [u32; 280],
) {
    let mut run_length = 0;
    while run_length < 4096 && it.peek() == Some(&pixel) {
        run_length += 1;
        it.next();
    }
    if run_length > 0 {
        if run_length <= 4 {
            let symbol = 256 + run_length - 1;
            frequencies1[symbol] += 1;
        } else {
            let (symbol, _extra_bits) = length_to_symbol(run_length as u16);
            frequencies1[256 + symbol as usize] += 1;
        }
    }
}

#[inline(always)]
fn write_run<W: Write>(
    w: &mut BitWriter<W>,
    pixel: &[u8],
    it: &mut std::iter::Peekable<ChunksExact<u8>>,
    codes1: &[u16; 280],
    lengths1: &[u8; 280],
) -> io::Result<()> {
    let mut run_length = 0;
    while run_length < 4096 && it.peek() == Some(&pixel) {
        run_length += 1;
        it.next();
    }
    if run_length > 0 {
        if run_length <= 4 {
            let symbol = 256 + run_length - 1;
            w.write_bits(u64::from(codes1[symbol]), lengths1[symbol])?;
        } else {
            let (symbol, extra_bits) = length_to_symbol(run_length as u16);
            w.write_bits(
                u64::from(codes1[256 + symbol as usize]),
                lengths1[256 + symbol as usize],
            )?;
            w.write_bits(
                (run_length as u64 - 1) & ((1 << extra_bits) - 1),
                extra_bits,
            )?;
        }
    }
    Ok(())
}

/// Allows fine-tuning some encoder parameters.
///
/// Pass to [`WebPEncoder::set_params()`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct EncoderParams {
    /// Use a predictor transform. Enabled by default.
    pub use_predictor_transform: bool,
    /// Use the lossy encoding to encode the image using the VP8 compression format.
    pub use_lossy: bool,
    /// A quality value for the lossy encoding that must be between 0 and 100. Defaults to 95.
    pub lossy_quality: u8,
}

impl Default for EncoderParams {
    fn default() -> Self {
        Self {
            use_predictor_transform: true,
            use_lossy: false,
            lossy_quality: 95,
        }
    }
}

/// Encode image data losslessly with the indicated color type.
///
/// # Panics
///
/// Panics if the image data is not of the indicated dimensions.
pub(crate) fn encode_frame_lossless<W: Write>(
    writer: W,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    params: EncoderParams,
    implicit_dimensions: bool,
) -> Result<(), EncodingError> {
    let bytes_per_pixel = match color {
        ColorType::L8 => 1,
        ColorType::La8 => 2,
        ColorType::Rgb8 => 3,
        ColorType::Rgba8 => 4,
    };

    assert_eq!(
        (u64::from(width) * u64::from(height)).saturating_mul(bytes_per_pixel),
        data.len() as u64
    );

    if width == 0 || width > 16384 || height == 0 || height > 16384 {
        return Err(EncodingError::InvalidDimensions);
    }

    // expand to RGBA
    let pixels: Vec<u8> = match color {
        ColorType::L8 => data.iter().flat_map(|&p| [p, p, p, 255]).collect(),
        ColorType::La8 => data
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        ColorType::Rgb8 => data
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        ColorType::Rgba8 => data.to_vec(),
    };

    // Indexing colors drops the predictor transform, which suits smooth
    // images such as grayscale photos better, so index only when the indices
    // look cheaper to code than the predicted pixels.
    let width = width as usize;
    let palette = palette(&pixels).filter(|(palette, indices)| {
        indexed_cost(indices, width, palette.len())
            <= predicted_cost(&pixels, width, params.use_predictor_transform)
    });
    let (pixels, palette) = match palette {
        Some((palette, indices)) => (
            pack_indices(&indices, width, palette.len(), pixels),
            Some(palette),
        ),
        None => (pixels, None),
    };

    encode_pixels(
        writer,
        pixels,
        width as u32,
        height,
        color,
        &params,
        implicit_dimensions,
        palette.as_deref(),
    )
}

/// Rows estimates look at: one in this many
const SAMPLED_ROWS: usize = 8;

/// The bits an ideal entropy coder needs for the symbols counted in
/// `histogram`
fn entropy_bits(histogram: &[u32]) -> f64 {
    let total: f64 = histogram.iter().map(|&count| f64::from(count)).sum();
    histogram
        .iter()
        .filter(|&&count| count > 0)
        .map(|&count| f64::from(count) * (total / f64::from(count)).log2())
        .sum()
}

/// How many bits an index takes when packed for a palette of `colors`
fn index_bits(colors: usize) -> usize {
    match colors {
        0..=2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        _ => 8,
    }
}

/// Indices packed into bytes `bits` at a time, the first in the lowest bits
fn packed_bytes(row: &[u8], bits: usize) -> impl Iterator<Item = u8> + '_ {
    row.chunks(8 / bits).map(move |chunk| {
        chunk
            .iter()
            .enumerate()
            .fold(0, |byte, (i, &index)| byte | index << (i * bits))
    })
}

/// An estimate of the bits needed for the packed `indices` of an image
/// `width` pixels wide with a palette of `colors`, from a sample of rows
fn indexed_cost(indices: &[u8], width: usize, colors: usize) -> f64 {
    let bits = index_bits(colors);
    let mut histogram = [0u32; 256];
    for row in indices.chunks_exact(width).step_by(SAMPLED_ROWS) {
        let mut previous = None;
        for byte in packed_bytes(row, bits) {
            // a repeated pixel continues a run, which costs next to nothing
            if previous != Some(byte) {
                histogram[byte as usize] += 1;
            }
            previous = Some(byte);
        }
    }
    entropy_bits(&histogram)
}

/// An estimate of the bits needed for RGBA `pixels`, `width` pixels wide,
/// after the subtract green and, if `predict`, the predictor transform, from
/// a sample of rows
fn predicted_cost(pixels: &[u8], width: usize, predict: bool) -> f64 {
    let subtract_green = |p: &[u8]| [p[0].wrapping_sub(p[1]), p[1], p[2].wrapping_sub(p[1]), p[3]];
    let row_bytes = width * 4;

    let mut histograms = [[0u32; 256]; 4];
    for y in (0..pixels.len() / row_bytes).step_by(SAMPLED_ROWS) {
        let row = &pixels[y * row_bytes..][..row_bytes];
        let mut previous = None;
        for (x, pixel) in row.chunks_exact(4).enumerate() {
            // the pixel above, or to the left in the first row, as the
            // predictor transform uses them
            let reference = match (y, x) {
                _ if !predict => [0; 4],
                (0, 0) => [0, 0, 0, 255],
                (0, _) => subtract_green(&row[x * 4 - 4..x * 4]),
                _ => subtract_green(&pixels[(y - 1) * row_bytes + x * 4..][..4]),
            };
            let pixel = subtract_green(pixel);
            let residual: [u8; 4] = std::array::from_fn(|c| pixel[c].wrapping_sub(reference[c]));
            // a repeated residual continues a run, which costs next to nothing
            if previous != Some(residual) {
                for c in 0..4 {
                    histograms[c][residual[c] as usize] += 1;
                }
            }
            previous = Some(residual);
        }
    }
    histograms
        .iter()
        .map(|histogram| entropy_bits(histogram))
        .sum()
}

/// The distinct colors of RGBA `pixels` in the order they first appear, if
/// there are at most 256, and the index of each pixel's color
fn palette(pixels: &[u8]) -> Option<(Vec<[u8; 4]>, Vec<u8>)> {
    // an open addressing hash table at most a quarter full, holding the
    // index of a color plus one, 0 meaning empty
    const SLOTS: usize = 1024;
    let mut keys = [0u32; SLOTS];
    let mut slots = [0u16; SLOTS];

    let mut colors = Vec::new();
    let mut indices = Vec::with_capacity(pixels.len() / 4);
    let mut last = None;
    for pixel in pixels.chunks_exact(4) {
        let color = u32::from_le_bytes(pixel.try_into().unwrap());
        let index = match last {
            Some((last_color, index)) if last_color == color => index,
            _ => {
                let mut slot = (color.wrapping_mul(0x9E37_79B1) >> 22) as usize;
                while slots[slot] != 0 && keys[slot] != color {
                    slot = (slot + 1) % SLOTS;
                }
                if slots[slot] == 0 {
                    if colors.len() == 256 {
                        return None;
                    }
                    colors.push(color.to_le_bytes());
                    (keys[slot], slots[slot]) = (color, colors.len() as u16);
                }
                (slots[slot] - 1) as u8
            }
        };
        last = Some((color, index));
        indices.push(index);
    }
    Some((colors, indices))
}

/// `indices` of an image `width` pixels wide as RGBA pixels holding them in
/// the green channel, packed into a byte as tightly as a palette of `colors`
/// allows
///
/// The packed pixels are written over `buffer`, which must hold at least
/// one RGBA pixel per index.
fn pack_indices(indices: &[u8], width: usize, colors: usize, mut buffer: Vec<u8>) -> Vec<u8> {
    let bits = index_bits(colors);
    let bytes = indices
        .chunks_exact(width)
        .flat_map(|row| packed_bytes(row, bits));
    let mut len = 0;
    for (pixel, byte) in buffer.chunks_exact_mut(4).zip(bytes) {
        pixel.copy_from_slice(&[0, byte, 0, 0]);
        len += 4;
    }
    buffer.truncate(len);
    buffer
}

/// Write `palette` as the color table of a color indexing transform: an
/// image one pixel high, each color stored as its difference to the one
/// before
fn write_color_table<W: Write>(w: &mut BitWriter<W>, palette: &[[u8; 4]]) -> io::Result<()> {
    let mut previous = [0; 4];
    let deltas: Vec<[u8; 4]> = palette
        .iter()
        .map(|color| {
            let delta = std::array::from_fn(|i| color[i].wrapping_sub(previous[i]));
            previous = *color;
            delta
        })
        .collect();

    let mut frequencies_green = [0u32; 280];
    let mut frequencies = [[0u32; 256]; 3];
    for delta in &deltas {
        frequencies_green[delta[1] as usize] += 1;
        frequencies[0][delta[0] as usize] += 1;
        frequencies[1][delta[2] as usize] += 1;
        frequencies[2][delta[3] as usize] += 1;
    }

    let mut lengths_green = [0u8; 280];
    let mut codes_green = [0u16; 280];
    let mut lengths = [[0u8; 256]; 3];
    let mut codes = [[0u16; 256]; 3];

    w.write_bits(0x0, 1)?; // no color cache
    write_huffman_tree(w, &frequencies_green, &mut lengths_green, &mut codes_green)?;
    for i in 0..3 {
        write_huffman_tree(w, &frequencies[i], &mut lengths[i], &mut codes[i])?;
    }
    write_single_entry_huffman_tree(w, 0)?; // distance

    for delta in &deltas {
        let green = delta[1] as usize;
        w.write_bits(u64::from(codes_green[green]), lengths_green[green])?;
        for (i, &channel) in [delta[0], delta[2], delta[3]].iter().enumerate() {
            let channel = channel as usize;
            w.write_bits(u64::from(codes[i][channel]), lengths[i][channel])?;
        }
    }
    Ok(())
}

/// Encode RGBA `pixels`, or with a `palette` the indices packed into them
/// by [`pack_indices`]
#[allow(clippy::too_many_arguments)]
fn encode_pixels<W: Write>(
    writer: W,
    mut pixels: Vec<u8>,
    width: u32,
    height: u32,
    color: ColorType,
    params: &EncoderParams,
    implicit_dimensions: bool,
    palette: Option<&[[u8; 4]]>,
) -> Result<(), EncodingError> {
    let w = &mut BitWriter {
        writer,
        buffer: 0,
        nbits: 0,
    };

    if !implicit_dimensions {
        w.write_bits(0x2f, 8)?; // signature
        w.write_bits(u64::from(width) - 1, 14)?;
        w.write_bits(u64::from(height) - 1, 14)?;

        w.write_bits(u64::from(color.has_alpha()), 1)?; // alpha used
        w.write_bits(0x0, 3)?; // version
    }

    // with a palette only the indices in the green channel are coded
    let coded = match palette {
        Some(palette) => {
            // color indexing transform
            w.write_bits(0b111, 3)?;
            w.write_bits(palette.len() as u64 - 1, 8)?;
            write_color_table(w, palette)?;
            ColorType::L8
        }
        None => color,
    };
    let (is_color, is_alpha) = match coded {
        ColorType::L8 => (false, false),
        ColorType::La8 => (false, true),
        ColorType::Rgb8 => (true, false),
        ColorType::Rgba8 => (true, true),
    };
    let predict = palette.is_none() && params.use_predictor_transform;

    // subtract green transform
    if palette.is_none() {
        w.write_bits(0b101, 3)?;
    }

    // predictor transform
    if predict {
        w.write_bits(0b111001, 6)?;
        w.write_bits(0x0, 1)?; // no color cache
        write_single_entry_huffman_tree(w, 2)?;
        for _ in 0..4 {
            write_single_entry_huffman_tree(w, 0)?;
        }
    }

    // transforms done
    w.write_bits(0x0, 1)?;

    // color cache
    w.write_bits(0x0, 1)?;

    // meta-huffman codes
    w.write_bits(0x0, 1)?;

    // compute subtract green transform
    if palette.is_none() {
        for pixel in pixels.chunks_exact_mut(4) {
            pixel[0] = pixel[0].wrapping_sub(pixel[1]);
            pixel[2] = pixel[2].wrapping_sub(pixel[1]);
        }
    }

    // compute predictor transform
    if predict {
        let row_bytes = width as usize * 4;
        for y in (1..height as usize).rev() {
            let (prev, current) =
                pixels[(y - 1) * row_bytes..][..row_bytes * 2].split_at_mut(row_bytes);
            for (c, p) in current.iter_mut().zip(prev) {
                *c = c.wrapping_sub(*p);
            }
        }
        for i in (4..row_bytes).rev() {
            pixels[i] = pixels[i].wrapping_sub(pixels[i - 4]);
        }
        pixels[3] = pixels[3].wrapping_sub(255);
    }

    // compute frequencies
    let mut frequencies0 = [0u32; 256];
    let mut frequencies1 = [0u32; 280];
    let mut frequencies2 = [0u32; 256];
    let mut frequencies3 = [0u32; 256];
    let mut it = pixels.chunks_exact(4).peekable();
    match coded {
        ColorType::L8 => {
            frequencies0[0] = 1;
            frequencies2[0] = 1;
            frequencies3[0] = 1;
            while let Some(pixel) = it.next() {
                frequencies1[pixel[1] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
        ColorType::La8 => {
            frequencies0[0] = 1;
            frequencies2[0] = 1;
            while let Some(pixel) = it.next() {
                frequencies1[pixel[1] as usize] += 1;
                frequencies3[pixel[3] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
        ColorType::Rgb8 => {
            frequencies3[0] = 1;
            while let Some(pixel) = it.next() {
                frequencies0[pixel[0] as usize] += 1;
                frequencies1[pixel[1] as usize] += 1;
                frequencies2[pixel[2] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
        ColorType::Rgba8 => {
            while let Some(pixel) = it.next() {
                frequencies0[pixel[0] as usize] += 1;
                frequencies1[pixel[1] as usize] += 1;
                frequencies2[pixel[2] as usize] += 1;
                frequencies3[pixel[3] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
    }

    // compute and write huffman codes
    let mut lengths0 = [0u8; 256];
    let mut lengths1 = [0u8; 280];
    let mut lengths2 = [0u8; 256];
    let mut lengths3 = [0u8; 256];
    let mut codes0 = [0u16; 256];
    let mut codes1 = [0u16; 280];
    let mut codes2 = [0u16; 256];
    let mut codes3 = [0u16; 256];
    write_huffman_tree(w, &frequencies1, &mut lengths1, &mut codes1)?;
    if is_color {
        write_huffman_tree(w, &frequencies0, &mut lengths0, &mut codes0)?;
        write_huffman_tree(w, &frequencies2, &mut lengths2, &mut codes2)?;
    } else {
        write_single_entry_huffman_tree(w, 0)?;
        write_single_entry_huffman_tree(w, 0)?;
    }
    if is_alpha {
        write_huffman_tree(w, &frequencies3, &mut lengths3, &mut codes3)?;
    } else if predict {
        write_single_entry_huffman_tree(w, 0)?;
    } else {
        write_single_entry_huffman_tree(w, 255)?;
    }
    write_single_entry_huffman_tree(w, 1)?;

    // Write image data
    let mut it = pixels.chunks_exact(4).peekable();
    match coded {
        ColorType::L8 => {
            while let Some(pixel) = it.next() {
                w.write_bits(
                    u64::from(codes1[pixel[1] as usize]),
                    lengths1[pixel[1] as usize],
                )?;
                write_run(w, pixel, &mut it, &codes1, &lengths1)?;
            }
        }
        ColorType::La8 => {
            while let Some(pixel) = it.next() {
                let len1 = lengths1[pixel[1] as usize];
                let len3 = lengths3[pixel[3] as usize];

                let code = u64::from(codes1[pixel[1] as usize])
                    | (u64::from(codes3[pixel[3] as usize]) << len1);

                w.write_bits(code, len1 + len3)?;
                write_run(w, pixel, &mut it, &codes1, &lengths1)?;
            }
        }
        ColorType::Rgb8 => {
            while let Some(pixel) = it.next() {
                let len1 = lengths1[pixel[1] as usize];
                let len0 = lengths0[pixel[0] as usize];
                let len2 = lengths2[pixel[2] as usize];

                let code = u64::from(codes1[pixel[1] as usize])
                    | (u64::from(codes0[pixel[0] as usize]) << len1)
                    | (u64::from(codes2[pixel[2] as usize]) << (len1 + len0));

                w.write_bits(code, len1 + len0 + len2)?;
                write_run(w, pixel, &mut it, &codes1, &lengths1)?;
            }
        }
        ColorType::Rgba8 => {
            while let Some(pixel) = it.next() {
                let len1 = lengths1[pixel[1] as usize];
                let len0 = lengths0[pixel[0] as usize];
                let len2 = lengths2[pixel[2] as usize];
                let len3 = lengths3[pixel[3] as usize];

                let code = u64::from(codes1[pixel[1] as usize])
                    | (u64::from(codes0[pixel[0] as usize]) << len1)
                    | (u64::from(codes2[pixel[2] as usize]) << (len1 + len0))
                    | (u64::from(codes3[pixel[3] as usize]) << (len1 + len0 + len2));

                w.write_bits(code, len1 + len0 + len2 + len3)?;
                write_run(w, pixel, &mut it, &codes1, &lengths1)?;
            }
        }
    }

    w.flush()?;
    Ok(())
}
