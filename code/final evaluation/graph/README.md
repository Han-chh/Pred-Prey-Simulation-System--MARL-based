# TensorBoard Merge + Graph Export

## Dependencies
- `tensorboard`
- `matplotlib`
- `numpy`

## Merge events
```bash
python /Users/hankchen/Desktop/code/final\ evaluation/graph/merge_events.py \
  --event1 "/Users/hankchen/Desktop/code/final evaluation/data/training data/events.out.tfevents.1771942753.HankdeMacBook-Air.local.15851.0" \
  --event2 "/Users/hankchen/Desktop/code/final evaluation/data/training data/events.out.tfevents.1771986427.HankdeMacBook-Air.local.18865.0" \
  --outdir "/Users/hankchen/Desktop/code/final evaluation/graph/merged_logs"
```

## Export graphs
```bash
python /Users/hankchen/Desktop/code/final\ evaluation/graph/graphing.py \
  --logdir "/Users/hankchen/Desktop/code/final evaluation/graph/merged_logs" \
  --outdir "/Users/hankchen/Desktop/code/final evaluation/graph" \
  --dpi 250
```

The exported PNG files are written under the same directory structure as the merged logdir.
