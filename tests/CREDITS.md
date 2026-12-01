This document describes how the images in the tests directory were obtained.

# Source images

The files in the _images_ directory are WebP images used to test the decoder.

## images/gallery1

Downloaded from https://developers.google.com/speed/webp/gallery1.

## images/gallery2

Downloaded from https://developers.google.com/speed/webp/gallery2

## images/animated

Manually created using imagemagick...

random.webp:
```
convert -delay 10 -size 64x63 xc: xc: xc: +noise Random -define webp:lossless=true random_lossless.webp
```

random2.webp:
```
convert -delay 15 -size 99x87 xc: xc: xc: xc: +noise Random -define webp:lossless=false random_lossy.webp
```

dispose_background.webp: an opaque rectangle moving over a transparent canvas, written by
Pillow (libwebp's animation encoder). Frames after the first are opaque lossy sub-frames, and
each previous frame is disposed to the background:
```python
frames = []
for i in range(6):
    im = Image.new("RGBA", (200, 150), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle([i * 20, i * 10, i * 20 + 60, i * 10 + 40], fill=(255, i * 40, 0, 255))
    frames.append(im)
frames[0].save("dispose_background.webp", save_all=True, append_images=frames[1:], duration=100, loop=0)
```

reset_animation.webp: three solid 2x2 frames on a 6x2 canvas, all disposed to none and not
blended, so all three remain visible on the final canvas. Made from three 2x2 PNGs encoded
with `cwebp -lossless -exact`:
```
webpmux -frame red.webp +100+0+0+0-b -frame green.webp +100+2+0+0-b -frame blue.webp +100+4+0+0-b -loop 0 -bgcolor 0,0,0,0 -o reset_animation.webp
```

## images/regression

color_index.webp: Manually constructed to reproduce decoding error.
tiny.webp: Provided in a [bug report](https://github.com/image-rs/image-webp/issues/81).
lossless_indexed_{1,2,4}bit_palette.webp: Manually created with GIMP

# Reference images

These files are all PNGs with contents that should exactly match the associated WebP file in the _images_ directory.

## reference/gallery1 and reference/gallery2

These files were all produced by running dwebp with the default settings.

## reference/gallery1_nofancy

These files were produced by running dwebp with the `nofancy` option.

## reference/animated

random-lossless-N.png:

```
for i in {1..3}; do webpmux -get frame ${i} ../../images/animated/random_lossless.webp -o random_lossless-${i}.png && convert random_lossless-${i}.png random_lossless-${i}.png; done
```

random-lossy-N.png:

```
for i in {1..4}; do webpmux -get frame ${i} ../../images/animated/random_lossy.webp -o random_lossy-${i}.png && dwebp random_lossy-${i}.png -o random_lossy-${i}.png; done
```

dispose_background-N.png: the composited frames as decoded by Pillow (libwebp's animation decoder):

```python
im = Image.open("../../images/animated/dispose_background.webp")
for i in range(im.n_frames):
    im.seek(i)
    im.convert("RGBA").save(f"dispose_background-{i + 1}.png")
```

## reference/regression

color_index.png: Converted with dwebp.
tiny.png: Converted with dwebp.
lossless_indexed_{1,2,4}bit_palette.png: Converted with GIMP.
