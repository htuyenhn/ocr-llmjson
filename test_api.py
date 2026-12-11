import sys
import time
import requests

BASE_URL = "http://127.0.0.1:8000"


def main(image_path: str = "sample.jpg"):
    health_resp = requests.get(f"{BASE_URL}/health", timeout=15)
    health_resp.raise_for_status()
    print("Health:", health_resp.json())

    t0 = time.perf_counter()
    with open(image_path, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/ocr",
            files={"file": (image_path, f, "image/jpeg")},
            timeout=120,
        )
    wall_ms = round((time.perf_counter() - t0) * 1000, 2)

    print(f"HTTP {resp.status_code} | Wall time: {wall_ms} ms")
    resp.raise_for_status()

    data = resp.json()
    print(f"Server elapsed: {data.get('elapsed_ms')} ms | Lines: {data.get('line_count')}")
    print("--- FULL TEXT ---")
    print(data.get("full_text", ""))


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    main(target)
