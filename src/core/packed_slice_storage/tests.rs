use super::PackedSliceStorage;
use std::iter;

#[test]
fn compaction_preserves_live_ranges_and_reuses_storage_across_removals() {
    let mut storage = PackedSliceStorage::<u64>::default();
    storage.store(&[90, 91, 92]);
    let first = storage.store(&[3, 3, 7]);
    storage.store(&[8]);
    let second = storage.store(&[u64::MAX, 42]);
    let empty = storage.store(&[]);
    let mut live = [second, empty, first, first];
    let original_pointer = storage.values.as_ptr();
    let original_capacity = storage.values.capacity();

    storage.compact(live.iter_mut());
    assert_eq!(live, [second, empty, first, first]);
    assert_eq!(storage.values.as_ptr(), original_pointer);
    storage.request_compaction();
    storage.compact(live.iter_mut());
    assert_eq!(storage.values, [u64::MAX, 42, 3, 3, 7, 3, 3, 7]);
    assert_eq!(storage.get(live[0]), [u64::MAX, 42]);
    assert!(storage.get(live[1]).is_empty());
    assert_eq!(storage.get(live[2]), [3, 3, 7]);
    assert_eq!(storage.get(live[3]), [3, 3, 7]);
    assert!(storage.compacted.is_empty());

    let mut remaining = [live[3], live[0], live[1]];
    storage.request_compaction();
    storage.compact(remaining.iter_mut());
    assert_eq!(storage.values, [3, 3, 7, u64::MAX, 42]);
    assert_eq!(storage.get(remaining[0]), [3, 3, 7]);
    assert_eq!(storage.get(remaining[1]), [u64::MAX, 42]);
    assert!(storage.get(remaining[2]).is_empty());
    assert_eq!(storage.values.as_ptr(), original_pointer);
    assert_eq!(storage.values.capacity(), original_capacity);
    assert!(storage.compacted.is_empty());

    storage.clear_caches();
    assert_eq!(storage.get(remaining[0]), [3, 3, 7]);
    assert_eq!(storage.get(remaining[1]), [u64::MAX, 42]);
    assert!(storage.get(remaining[2]).is_empty());
    storage.request_compaction();
    storage.compact(iter::empty());
    assert!(storage.values.is_empty());
    assert!(storage.compacted.is_empty());

    storage.request_compaction();
    storage.clear();
    let replacement = storage.store(&[5, 4]);
    storage.compact(iter::empty());
    assert_eq!(storage.get(replacement), [5, 4]);
    assert_eq!(replacement.start, 0);
}
