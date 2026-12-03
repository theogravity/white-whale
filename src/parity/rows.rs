use std::ops::Range;

const INPUT_POSITIONS: [usize; 4] = [224, 225, 1669, 1670];

#[derive(Clone, Copy)]
pub(crate) struct RowSpan {
    pub(crate) pos: usize,
    pub(crate) rows: usize,
    pub(crate) stride: usize,
}

impl RowSpan {
    pub(crate) fn plain(pos: usize, rows: usize) -> Self {
        Self {
            pos,
            rows,
            stride: 1,
        }
    }

    pub(crate) fn selected(self) -> impl Iterator<Item = Row> {
        INPUT_POSITIONS
            .into_iter()
            .enumerate()
            .filter_map(move |(i, pos)| {
                let record = pos.checked_div(self.stride)?;
                if i > 0 && INPUT_POSITIONS[i - 1] / self.stride == record {
                    return None;
                }
                // A split inside a pair emits that pair in the next span, which
                // starts with the carried token. Incomplete pairs have no row.
                let local = record.checked_sub(self.pos / self.stride)?;
                (local < self.rows).then_some(Row {
                    record,
                    local,
                    inputs: record * self.stride..(record + 1) * self.stride,
                })
            })
    }

    pub(crate) fn row_width(self, slots: usize) -> Option<usize> {
        (self.rows != 0 && slots >= self.rows && slots % self.rows == 0).then(|| slots / self.rows)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Row {
    pub(crate) record: usize,
    pub(crate) local: usize,
    pub(crate) inputs: Range<usize>,
}

impl Row {
    pub(crate) fn storage(&self, row_width: usize) -> Range<usize> {
        self.local * row_width..(self.local + 1) * row_width
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_same_absolute_tokens_across_cold_producer_and_restored_chunks() {
        let coordinates = |span: RowSpan| {
            span.selected()
                .map(|r| (r.record, r.local))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            coordinates(RowSpan::plain(0, 1792)),
            [(224, 224), (225, 225), (1669, 1669), (1670, 1670)]
        );
        assert_eq!(
            coordinates(RowSpan::plain(0, 1600)),
            [(224, 224), (225, 225)]
        );
        assert!(coordinates(RowSpan::plain(1600, 48)).is_empty());
        assert_eq!(
            coordinates(RowSpan::plain(1600, 192)),
            [(1669, 69), (1670, 70)]
        );
        assert_eq!(coordinates(RowSpan::plain(1669, 1)), [(1669, 0)]);
        assert_eq!(coordinates(RowSpan::plain(1670, 1)), [(1670, 0)]);
    }

    #[test]
    fn maps_compressed_records_even_when_the_span_starts_with_a_carry() {
        let compressed = |pos, rows| RowSpan {
            pos,
            rows,
            stride: 2,
        };
        let cold = compressed(0, 896).selected().collect::<Vec<_>>();
        assert_eq!(
            cold.iter().map(|r| r.record).collect::<Vec<_>>(),
            [112, 834, 835]
        );
        assert_eq!(cold[0].inputs, 224..226);
        assert_eq!(cold[1].inputs, 1668..1670);
        assert_eq!(cold[2].inputs, 1670..1672);
        assert!(compressed(0, 112).selected().next().is_none());
        let carried = compressed(225, 1).selected().next().unwrap();
        assert_eq!(carried.inputs, cold[0].inputs);
        assert_eq!(carried.storage(584), 0..584);
        let restored = compressed(1600, 96).selected().collect::<Vec<_>>();
        assert_eq!(restored[0].inputs, cold[1].inputs);
        assert_eq!(restored[0].storage(584), 34 * 584..35 * 584);
        assert_eq!(restored[1].storage(132), 35 * 132..36 * 132);
    }

    #[test]
    fn uses_storage_slots_for_packed_bf16_rows() {
        let span = RowSpan::plain(1600, 192);
        let width = span.row_width(192 * 512 / 2).unwrap();
        assert_eq!(width * 4 / 2, 512);
        assert_eq!(
            span.selected().next().unwrap().storage(width),
            69 * 256..70 * 256
        );
        assert!(span.row_width(192 * 256 - 1).is_none());
        assert!(RowSpan::plain(224, 0).row_width(0).is_none());
        assert!(RowSpan {
            pos: 224,
            rows: 1,
            stride: 0
        }
        .selected()
        .next()
        .is_none());
    }
}
