# Model Weight Conversion and JS Inference Guide

This document explains how to convert a trained MAPPO model (`.pt`) into a JSON format that can be used in the browser/Node.js, and how to perform inference for decision-making.

## 1. Model Conversion (Python)

Use the provided conversion script to extract PyTorch weights and reorganize them into a structured JSON format.

### Run the Conversion
Make sure you are in the `ML` environment:

```bash
python3 py\ Training/training/utils/convert_weights.py
```

### Output Files
The converted files will be saved to:

- `js/weights/predator_weights.json`
- `js/weights/prey_weights.json`

### JSON Structure Description
```json
{
  "metadata": {
    "actor_type": "predator",
    "layers": ["fc1.weight", "fc1.bias", "..."]
  },
  "weights": {
    "fc1.weight": [[...], [...]],
    "fc1.bias": [...]
  }
}
```

## 2. JavaScript Inference Integration

### Import the Module
```javascript
import { ModelInference } from './inference.js';

const predatorModel = new ModelInference();
await predatorModel.loadWeights('./weights/predator_weights.json');
```

### Perform Decision Inference
Pass in the normalized observation vector to obtain the movement direction and lunge duration:

```javascript
// Example observation: [energy, p1_dx, p1_dy, p1_e, ...]
const obs = new Float32Array(31);
const decision = predatorModel.predictPredator(obs);

console.log("Suggested direction:", decision.direction); // [ux, uy]
console.log("Suggested lunge duration:", decision.lungeTime);
```