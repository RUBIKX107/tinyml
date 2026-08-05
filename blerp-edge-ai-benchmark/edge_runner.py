import time
import torch
from torchvision import models, transforms
from PIL import Image
import json

class EdgeRunner:
    def __init__(self):
        # Load a lightweight, pre-trained local model
        print("Loading local MobileNetV3 model for Edge inference...")
        self.weights = models.MobileNet_V3_Small_Weights.DEFAULT
        self.model = models.mobilenet_v3_small(weights=self.weights)
        self.model.eval()
        self.preprocess = self.weights.transforms()

    def run_inference(self, image_path: str) -> dict:
        """Executes local inference and records BLERP metrics."""
        start_time = time.perf_counter()
        
        # Load image
        img = Image.open(image_path).convert("RGB")
        input_tensor = self.preprocess(img).unsqueeze(0)

        # On-Device Inference
        with torch.no_grad():
            output = self.model(input_tensor)
            prediction_id = output.argmax(dim=1).item()
            category_name = self.weights.meta["categories"][prediction_id]

        latency_ms = (time.perf_counter() - start_time) * 1000

        # BLERP Evaluation for Edge
        metrics = {
            "mode": "EDGE",
            "prediction": category_name,
            "metrics": {
                "bandwidth_kb": 0.0,            # No raw image sent over the network
                "latency_ms": round(latency_ms, 2),
                "estimated_cost_usd": 0.0,      # Local hardware running post-CAPEX
                "reliable_offline": True,      # Can execute without internet
                "privacy_preserved": True       # Raw image never leaves local RAM
            }
        }
        return metrics

if __name__ == "__main__":
    runner = EdgeRunner()
    # Test with a dummy image (Replace with your own image path)
    img = Image.new('RGB', (224, 224), color='red')
    img.save("sample.jpg")
    
    result = runner.run_inference("sample.jpg")
    print("\n--- EDGE RUNNER RESULT ---")
    print(json.dumps(result, indent=2))