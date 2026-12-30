/// 16 bit fixed point version of cos(PI/8) * sqrt(2) - 1
const CONST1: i32 = 20091;
/// 16 bit fixed point version of sin(PI/8) * sqrt(2)
const CONST2: i32 = 35468;

// inverse discrete cosine transform, used in decoding
pub(crate) fn idct4x4(block: &mut [i32]) {
    // Perform one length check up front to avoid subsequent bounds checks in this function
    assert!(block.len() >= 16);
    let block: &mut [i32; 16] = (&mut block[..16]).try_into().unwrap();
    let mut tmp = [0i32; 16];

    // Vertical pass. The reference implementation in RFC 6386 section 14.4 stores the
    // coefficients and intermediate results as 16-bit integers, but performs all arithmetic
    // in a C `int` (32-bit). We use wrapping i32 operations so malformed inputs cannot panic.
    for i in 0usize..4 {
        let a1 = block[i].wrapping_add(block[8 + i]);
        let b1 = block[i].wrapping_sub(block[8 + i]);

        let t1 = block[4 + i].wrapping_mul(CONST2) >> 16;
        let t2 = block[12 + i].wrapping_add(block[12 + i].wrapping_mul(CONST1) >> 16);
        let c1 = t1.wrapping_sub(t2);

        let t1 = block[4 + i].wrapping_add(block[4 + i].wrapping_mul(CONST1) >> 16);
        let t2 = block[12 + i].wrapping_mul(CONST2) >> 16;
        let d1 = t1.wrapping_add(t2);

        tmp[i] = a1.wrapping_add(d1);
        tmp[4 + i] = b1.wrapping_add(c1);
        tmp[12 + i] = a1.wrapping_sub(d1);
        tmp[8 + i] = b1.wrapping_sub(c1);
    }

    idct4x4_horizontal(&tmp, block);
}

// Keeping the horizontal pass out of line keeps both loops in a form LLVM will autovectorize
// instead of fully unrolling them into scalar code.
#[inline(never)]
fn idct4x4_horizontal(tmp: &[i32; 16], block: &mut [i32; 16]) {
    for i in 0usize..4 {
        let a1 = tmp[4 * i].wrapping_add(tmp[4 * i + 2]);
        let b1 = tmp[4 * i].wrapping_sub(tmp[4 * i + 2]);

        let t1 = tmp[4 * i + 1].wrapping_mul(CONST2) >> 16;
        let t2 = tmp[4 * i + 3].wrapping_add(tmp[4 * i + 3].wrapping_mul(CONST1) >> 16);
        let c1 = t1.wrapping_sub(t2);

        let t1 = tmp[4 * i + 1].wrapping_add(tmp[4 * i + 1].wrapping_mul(CONST1) >> 16);
        let t2 = tmp[4 * i + 3].wrapping_mul(CONST2) >> 16;
        let d1 = t1.wrapping_add(t2);

        block[4 * i] = a1.wrapping_add(d1).wrapping_add(4) >> 3;
        block[4 * i + 3] = a1.wrapping_sub(d1).wrapping_add(4) >> 3;
        block[4 * i + 1] = b1.wrapping_add(c1).wrapping_add(4) >> 3;
        block[4 * i + 2] = b1.wrapping_sub(c1).wrapping_add(4) >> 3;
    }
}

// 14.3 inverse walsh-hadamard transform, used in decoding
pub(crate) fn iwht4x4(block: &mut [i32]) {
    // Perform one length check up front to avoid subsequent bounds checks in this function
    assert!(block.len() >= 16);

    for i in 0usize..4 {
        let a1 = block[i] + block[12 + i];
        let b1 = block[4 + i] + block[8 + i];
        let c1 = block[4 + i] - block[8 + i];
        let d1 = block[i] - block[12 + i];

        block[i] = a1 + b1;
        block[4 + i] = c1 + d1;
        block[8 + i] = a1 - b1;
        block[12 + i] = d1 - c1;
    }

    for block in block.chunks_exact_mut(4) {
        let a1 = block[0] + block[3];
        let b1 = block[1] + block[2];
        let c1 = block[1] - block[2];
        let d1 = block[0] - block[3];

        let a2 = a1 + b1;
        let b2 = c1 + d1;
        let c2 = a1 - b1;
        let d2 = d1 - c1;

        block[0] = (a2 + 3) >> 3;
        block[1] = (b2 + 3) >> 3;
        block[2] = (c2 + 3) >> 3;
        block[3] = (d2 + 3) >> 3;
    }
}

pub(crate) fn wht4x4(block: &mut [i32; 16]) {
    // The intermediate results may overflow the types, so we stretch the type.
    fn fetch(block: &[i32], idx: usize) -> i64 {
        i64::from(block[idx])
    }

    // vertical
    for i in 0..4 {
        let a = fetch(block, i * 4) + fetch(block, i * 4 + 3);
        let b = fetch(block, i * 4 + 1) + fetch(block, i * 4 + 2);
        let c = fetch(block, i * 4 + 1) - fetch(block, i * 4 + 2);
        let d = fetch(block, i * 4) - fetch(block, i * 4 + 3);

        block[i * 4] = (a + b) as i32;
        block[i * 4 + 1] = (c + d) as i32;
        block[i * 4 + 2] = (a - b) as i32;
        block[i * 4 + 3] = (d - c) as i32;
    }

    // horizontal
    for i in 0..4 {
        let a1 = fetch(block, i) + fetch(block, i + 12);
        let b1 = fetch(block, i + 4) + fetch(block, i + 8);
        let c1 = fetch(block, i + 4) - fetch(block, i + 8);
        let d1 = fetch(block, i) - fetch(block, i + 12);

        let a2 = a1 + b1;
        let b2 = c1 + d1;
        let c2 = a1 - b1;
        let d2 = d1 - c1;

        let a3 = (a2 + if a2 > 0 { 1 } else { 0 }) / 2;
        let b3 = (b2 + if b2 > 0 { 1 } else { 0 }) / 2;
        let c3 = (c2 + if c2 > 0 { 1 } else { 0 }) / 2;
        let d3 = (d2 + if d2 > 0 { 1 } else { 0 }) / 2;

        block[i] = a3 as i32;
        block[i + 4] = b3 as i32;
        block[i + 8] = c3 as i32;
        block[i + 12] = d3 as i32;
    }
}

pub(crate) fn dct4x4(block: &mut [i32; 16]) {
    // The intermediate results may overflow the types, so we stretch the type.
    fn fetch(block: &[i32], idx: usize) -> i64 {
        i64::from(block[idx])
    }

    // vertical
    for i in 0..4 {
        let a = (fetch(block, i * 4) + fetch(block, i * 4 + 3)) * 8;
        let b = (fetch(block, i * 4 + 1) + fetch(block, i * 4 + 2)) * 8;
        let c = (fetch(block, i * 4 + 1) - fetch(block, i * 4 + 2)) * 8;
        let d = (fetch(block, i * 4) - fetch(block, i * 4 + 3)) * 8;

        block[i * 4] = (a + b) as i32;
        block[i * 4 + 2] = (a - b) as i32;
        block[i * 4 + 1] = ((c * 2217 + d * 5352 + 14500) >> 12) as i32;
        block[i * 4 + 3] = ((d * 2217 - c * 5352 + 7500) >> 12) as i32;
    }

    // horizontal
    for i in 0..4 {
        let a = fetch(block, i) + fetch(block, i + 12);
        let b = fetch(block, i + 4) + fetch(block, i + 8);
        let c = fetch(block, i + 4) - fetch(block, i + 8);
        let d = fetch(block, i) - fetch(block, i + 12);

        block[i] = ((a + b + 7) >> 4) as i32;
        block[i + 8] = ((a - b + 7) >> 4) as i32;
        block[i + 4] = (((c * 2217 + d * 5352 + 12000) >> 16) + if d != 0 { 1 } else { 0 }) as i32;
        block[i + 12] = ((d * 2217 - c * 5352 + 51000) >> 16) as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dct_inverse() {
        const BLOCK: [i32; 16] = [
            38, 6, 210, 107, 42, 125, 185, 151, 241, 224, 125, 233, 227, 8, 57, 96,
        ];

        let mut dct_block = BLOCK.clone();

        dct4x4(&mut dct_block);

        let mut inverse_dct_block = dct_block.clone();

        idct4x4(&mut inverse_dct_block);

        assert_eq!(BLOCK, inverse_dct_block);
    }
}
