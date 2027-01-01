# Release Notes

### Version 0.2.6

Bug fixes (decoding):
 - Fixed lossless decoding when a backward reference requires more bits than
   were buffered (#224)
 - Fixed disposal to background clearing pixels outside the previous frame's
   rectangle (#242)

Bug fixes (encoding):
 - Fixed carry propagation in lossy encoding (#223)
 - Fixed lossy encoding of L8 and La8 images to use studio-range BT.601 YUV with
   neutral chroma (#233)

Optimizations:
 - Faster lossy decoding by storing VP8 token probabilities as `u8` and
   unrolling the DCT token tree (#226)
 - Faster YUV-to-RGB conversion using 16-bit arithmetic (#241)
 - Faster decoding of lossy images with alpha (#227)
 - Faster loop filtering by processing 16 pixels of an edge at a time (#202)

### Version 0.2.5

Changes:
 - Added initial support for lossy encoding via `EncoderParams` (#161, #164,
   #167, #170)
 - Made lossless encoder output deterministic when Huffman code lengths are tied
   (#201)

Bug fixes:
 - Fixed several compositing bugs for animated images (#171, #178, #214)
 - Fixed off-by-one error in alpha blending (#210)
 - Fixed `reset_animation` not resetting the full animation state (#216)
 - Fixed decoding of lossless images with a width or height of exactly 16384
   pixels (#179)

### Version 0.2.4

Changes:
 - Changed default upscaling to bilinear interpolation to match libwebp (#147)

Bug fixes:
 - Fixed all remaining divergences against libwebp in loop filtering (#148, #149)

Optimizations:
 - Optimized predictors in lossless_transform (#152)
 - Improved performance of horizontal loop filtering (#151, #156)


### Version 0.2.3

Changes:
 - Do not reject images with ICC profile bit set but missing ICCP chunk (#143)

Bug Fixes:
 - Fixed a bug that caused the last chroma macroblock in the image to be sometimes decoded incorrectly (#144)

### Version 0.2.2

Changes:
 - Do not apply background color to animated images by default to better match libwebp behavior (#135)

Bug Fixes:
 - Fixed a bug in the loop filter causing subtly but noticeably incorrect decoding of some lossy images (#140)

Optimizations:
 - Remove bounds checks from color transform hot loop (#133)
 - Optimize resolving indexed images into RGB colors (#132, #134)

### Version 0.2.1

Changes:
 - Increased the required Rust compiler version to v1.80

Optimizations:
 - Removed bounds checks from hot loops in `read_coefficients()` (#121)
 - Faster YUV -> RGBA conversion for a 7% speedup on lossy RGBA images (#122)
 - Faster alpha blending for up to 20% speedup on animated images (#123)
 - Much faster arithmetic decoding for up to 30% speedup on lossy images (#124)
 - Avoid unnecessarily cloning image data for a 4% speedup (#126)

### Version 0.2.0

Breaking Changes:
- `WebPDecoder` now requires the passed reader implement `BufRead`.

Changes:
- Add `EncoderParams` to make predictor transform optional.

Bug Fixes:
- Several bug fixes in animation compositing.
- Fix indexing for filling image regions with tivial huffman codes.
- Properly update the color cache when trivial huffman codes are used.

Optimizations:
- Substantially faster decoding of lossless images, by switching to a
  table-based Huffman decoder and a variety of smaller optimizations.

### Version 0.1.3

Changes:
- Accept files with out-of-order "unknown" chunks.
- Switched to `quick-error` crate for faster compliation.

Bug Fixes:
- Fixed decoding of animations with ALPH chunks.
- Fixed encoding bug for extended WebP files.
- Resolved compliation problem with fuzz targets.

Optimizations:
- Faster YUV to RGB conversion.
- Improved `BitReader` logic.
- In-place decoding of lossless RGBA images.

### Version 0.1.2

- Export `decoder::LoopCount`.
- Fix decode bug in `read_quantization_indices` that caused some lossy images to
  appear washed out.
- Switch to `byteorder-lite` crate for byte order conversions.

### Version 0.1.1

- Fix RIFF size calculation in encoder.

### Version 0.1.0

- Initial release
