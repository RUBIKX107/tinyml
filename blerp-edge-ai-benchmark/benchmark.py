from edge_runner import EdgeRunner
from cloud_runner import CloudRunner
from PIL import Image
import os

def run_blerp_benchmark(image_path="sample.jpg"):
    # Create a simple test image if it doesn't exist
    if not os.path.exists(image_path):
        print(f"Creating a sample image at '{image_path}' for testing...")
        img = Image.new('RGB', (224, 224), color='red')
        img.save(image_path)

    edge = EdgeRunner()
    cloud = CloudRunner()

    edge_res = edge.run_inference(image_path)
    cloud_res = cloud.run_inference(image_path)

    print("\n================ BLERP COMPARISON SUMMARY ================")
    print(f"{'Metric':<20} | {'Edge AI':<15} | {'Cloud API':<15}")
    print("-" * 56)
    print(f"{'Bandwidth (KB)':<20} | {edge_res['metrics']['bandwidth_kb']:<15} | {cloud_res['metrics']['bandwidth_kb']:<15}")
    print(f"{'Latency (ms)':<20} | {edge_res['metrics']['latency_ms']:<15} | {cloud_res['metrics']['latency_ms']:<15}")
    print(f"{'Cost per call ($)':<20} | {edge_res['metrics']['estimated_cost_usd']:<15} | {cloud_res['metrics']['estimated_cost_usd']:<15}")
    print(f"{'Works Offline?':<20} | {str(edge_res['metrics']['reliable_offline']):<15} | {str(cloud_res['metrics']['reliable_offline']):<15}")
    print(f"{'Privacy Safe?':<20} | {str(edge_res['metrics']['privacy_preserved']):<15} | {str(cloud_res['metrics']['privacy_preserved']):<15}")

if __name__ == "__main__":
    run_blerp_benchmark("sample.jpg")