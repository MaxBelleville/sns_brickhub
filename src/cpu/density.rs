use crate::consts::{
    DENSITY_CORNERS_PER_AXIS, DENSITY_CORNERS_PER_CELL, DENSITY_CORNERS_PER_WORD,
    DENSITY_QUANT_SCALE, DENSITY_UNSET, DENSITY_WORDS_PER_CELL,
};
use bevy_math::UVec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BrickFill {
    Empty = 0,
    Full = 1,
    Partial = 2,
}

impl BrickFill {
    pub fn from_density(minimum: f32, maximum: f32, density_threshold: f32) -> Self {
        if minimum > density_threshold {
            Self::Empty
        } else if maximum <= density_threshold {
            Self::Full
        } else {
            Self::Partial
        }
    }

    pub fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            0 => Some(Self::Empty),
            1 => Some(Self::Full),
            2 => Some(Self::Partial),
            _ => None,
        }
    }

    pub fn bits(self) -> u32 {
        self as u32
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DensityClassifyOptions {
    pub density_threshold: f32,
    pub partial_brick_flag: Option<u32>,
}

impl DensityClassifyOptions {
    pub fn none(density_threshold: f32) -> Self {
        Self {
            density_threshold,
            partial_brick_flag: None,
        }
    }

    pub fn with_partial_brick_flag(density_threshold: f32, flag: u32) -> Self {
        Self {
            density_threshold,
            partial_brick_flag: Some(flag),
        }
    }
}

fn corner_index(corner: UVec3) -> usize {
    let axis = DENSITY_CORNERS_PER_AXIS;
    (corner.x as usize) + (corner.y as usize) * axis + (corner.z as usize) * axis * axis
}

pub fn corner_position(index: usize) -> UVec3 {
    let axis = DENSITY_CORNERS_PER_AXIS;
    UVec3::new(
        (index % axis) as u32,
        ((index / axis) % axis) as u32,
        (index / (axis * axis)) as u32,
    )
}

fn quantize(value: f32) -> u8 {
    let step = DENSITY_QUANT_SCALE / 128.0;
    let code = (value / step).round().clamp(-128.0, 127.0) as i32;
    (code + 128) as u8
}

fn dequantize(code: u8) -> f32 {
    (code as i16 - 128) as f32 * (DENSITY_QUANT_SCALE / 128.0)
}

pub struct DensityField {
    words: Vec<u32>,
}

impl Default for DensityField {
    fn default() -> Self {
        Self {
            words: vec![default_word(); DENSITY_WORDS_PER_CELL],
        }
    }
}

fn default_word() -> u32 {
    let code = quantize(DENSITY_UNSET);
    u32::from(code) | u32::from(code) << 8 | u32::from(code) << 16 | u32::from(code) << 24
}

impl DensityField {
    pub fn word_count() -> usize {
        DENSITY_WORDS_PER_CELL
    }

    pub fn fill_from_fn(&mut self, mut sample: impl FnMut(UVec3) -> f32) {
        let corner_count = DENSITY_CORNERS_PER_CELL;

        for word_index in 0..DENSITY_WORDS_PER_CELL {
            let mut word = 0u32;

            for lane in 0..DENSITY_CORNERS_PER_WORD {
                let index = word_index * DENSITY_CORNERS_PER_WORD + lane;

                let value = if index < corner_count {
                    sample(corner_position(index))
                } else {
                    DENSITY_UNSET
                };

                word |= u32::from(quantize(value)) << (lane * 8);
            }
            self.words[word_index] = word;
        }
    }

    pub fn fill_from_values(&mut self, values: &[f32]) {
        assert_eq!(values.len(), DENSITY_CORNERS_PER_CELL);

        for word_index in 0..DENSITY_WORDS_PER_CELL {
            let mut word = 0u32;

            for lane in 0..DENSITY_CORNERS_PER_WORD {
                let index = word_index * DENSITY_CORNERS_PER_WORD + lane;
                let value = values.get(index).copied().unwrap_or(DENSITY_UNSET);
                word |= u32::from(quantize(value)) << (lane * 8);
            }

            self.words[word_index] = word;
        }
    }

    pub fn corner_value(&self, index: usize) -> f32 {
        let word = self.words[index / DENSITY_CORNERS_PER_WORD];
        let lane = index % DENSITY_CORNERS_PER_WORD;
        let code = ((word >> (lane * 8)) & 0xff) as u8;
        dequantize(code)
    }

    pub fn corner(&self, corner: UVec3) -> f32 {
        self.corner_value(corner_index(corner))
    }

    pub fn set_corner(&mut self, corner: UVec3, value: f32) -> usize {
        let index = corner_index(corner);
        let word_index = index / DENSITY_CORNERS_PER_WORD;
        let lane = index % DENSITY_CORNERS_PER_WORD;
        let shift = lane * 8;
        let mask = !(0xffu32 << shift);

        self.words[word_index] =
            (self.words[word_index] & mask) | (u32::from(quantize(value)) << shift);
        word_index
    }

    pub fn word_slice(&self, from: usize, to: usize) -> &[u32] {
        &self.words[from..to]
    }

    pub fn word_len(&self) -> usize {
        self.words.len()
    }

    pub fn fill_from_words(&mut self, words: &[u32]) {
        assert_eq!(words.len(), DENSITY_WORDS_PER_CELL);
        self.words.copy_from_slice(words);
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

}
