//! Row slices of a source's tensors as tensors of their own.
//!
//! A model that only ever reads a contiguous band of a large matrix (a
//! language-model head restricted to a token range) registers the band as
//! its own weight: residency then holds and streams just those rows. Rows are
//! the outermost dimension (`shape[0]`); quant blocks never straddle rows, so
//! any row range is a whole number of blocks.

use crate::tensor::Shape;
use crate::weight::{OffsetView, WeightCatalog, WeightId, WeightReader, WeightSource};

/// One slice: rows `rows` of `base`, published as `id`.
#[derive(Clone, Debug)]
pub struct RowSlice {
    pub id: WeightId,
    pub base: WeightId,
    pub rows: std::ops::Range<usize>,
}

/// `inner` plus the [`RowSlice`]s (every inner tensor still served as is).
pub struct RowsSource<S: WeightSource> {
    inner: S,
    catalog: WeightCatalog,
    /// slice id -> (base id, byte offset, byte length).
    slices: std::collections::HashMap<WeightId, (WeightId, u64, u64)>,
}

#[derive(Debug)]
pub enum RowsError {
    /// The base tensor is not in the source.
    Missing(WeightId),
    /// The row range is empty or past the tensor's rows.
    Range(WeightId),
}

impl<S: WeightSource> RowsSource<S> {
    pub fn new(inner: S, slices: &[RowSlice]) -> Result<Self, RowsError> {
        let mut catalog = WeightCatalog::new();
        for (id, entry) in &inner.catalog().entries {
            catalog.entries.insert(id.clone(), entry.clone());
        }
        let mut map = std::collections::HashMap::new();
        for s in slices {
            let base = inner
                .catalog()
                .get(&s.base)
                .ok_or_else(|| RowsError::Missing(s.base.clone()))?;
            let rows = *base.shape.0.first().unwrap_or(&0);
            if s.rows.is_empty() || s.rows.end > rows {
                return Err(RowsError::Range(s.id.clone()));
            }
            let row_bytes = base.size / rows as u64;
            let (off, len) = (
                s.rows.start as u64 * row_bytes,
                s.rows.len() as u64 * row_bytes,
            );
            let mut shape = base.shape.0.clone();
            shape[0] = s.rows.len();
            let mut entry = base.clone();
            entry.offset += off;
            entry.size = len;
            entry.shape = Shape(shape);
            catalog.entries.insert(s.id.clone(), entry);
            map.insert(s.id.clone(), (s.base.clone(), off, len));
        }
        Ok(Self {
            inner,
            catalog,
            slices: map,
        })
    }
}

impl<S: WeightSource> WeightSource for RowsSource<S> {
    type Reader = OffsetView<S::Reader>;
    type Error = S::Error;
    fn catalog(&self) -> &WeightCatalog {
        &self.catalog
    }
    async fn open(&self, id: &WeightId) -> Result<Self::Reader, Self::Error> {
        match self.slices.get(id) {
            Some((base, off, len)) => Ok(OffsetView::new(self.inner.open(base).await?, *off, *len)),
            None => {
                let r = self.inner.open(id).await?;
                let len = r.len();
                Ok(OffsetView::new(r, 0, len))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::StorageEncoding;
    use crate::weight::WeightEntry;

    /// A source of one tensor `t` (4 rows of 3 bytes) over in-memory bytes.
    struct Mem(WeightCatalog, Vec<u8>);
    struct MemReader(Vec<u8>);

    impl WeightReader for MemReader {
        type Error = ();
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        async fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), ()> {
            let o = offset as usize;
            dst.copy_from_slice(&self.0[o..o + dst.len()]);
            Ok(())
        }
    }

    impl WeightSource for Mem {
        type Reader = MemReader;
        type Error = ();
        fn catalog(&self) -> &WeightCatalog {
            &self.0
        }
        async fn open(&self, _id: &WeightId) -> Result<MemReader, ()> {
            Ok(MemReader(self.1.clone()))
        }
    }

    fn mem() -> Mem {
        let mut c = WeightCatalog::new();
        c.entries.insert(
            WeightId("t".into()),
            WeightEntry {
                offset: 0,
                size: 12,
                encoding: Some(StorageEncoding::F32),
                encoding_label: "U8".into(),
                shape: Shape(vec![4, 3]),
            },
        );
        Mem(c, (0u8..12).collect())
    }

    #[test]
    fn serves_a_row_band_and_the_whole_tensor() {
        let src = RowsSource::new(
            mem(),
            &[RowSlice {
                id: WeightId("band".into()),
                base: WeightId("t".into()),
                rows: 1..3,
            }],
        )
        .unwrap();
        let e = src.catalog().get(&WeightId("band".into())).unwrap();
        assert_eq!((e.size, e.shape.0.clone()), (6, vec![2, 3]));
        let mut b = [0u8; 6];
        let mut r = pollster::block_on(src.open(&WeightId("band".into()))).unwrap();
        pollster::block_on(r.read_at(0, &mut b)).unwrap();
        assert_eq!(b, [3, 4, 5, 6, 7, 8]);
        let mut whole = [0u8; 12];
        let mut r = pollster::block_on(src.open(&WeightId("t".into()))).unwrap();
        pollster::block_on(r.read_at(0, &mut whole)).unwrap();
        assert_eq!(whole[11], 11);
        let bad = RowsSource::new(
            mem(),
            &[RowSlice {
                id: WeightId("x".into()),
                base: WeightId("t".into()),
                rows: 3..5,
            }],
        );
        assert!(matches!(bad, Err(RowsError::Range(_))));
    }
}
