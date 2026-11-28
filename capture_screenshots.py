"""
Captures high-resolution, actual application screenshots of all 7 CarbonIQ screens
using headless Chrome and Selenium directly from http://localhost:8501.
"""

import os
import time
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

def capture_all():
    output_dir = Path("docs/user-guide/screenshots")
    output_dir.mkdir(parents=True, exist_ok=True)

    screens = [
        ("screen_01_dashboard.png", "http://localhost:8501/?auth=true&screen=Home%20Dashboard", 4),
        ("screen_02_emissions_analytics.png", "http://localhost:8501/?auth=true&screen=Shipment%20Management", 4),
        ("screen_03_forecasting.png", "http://localhost:8501/?auth=true&screen=ML%20Predictions%20%26%20Forecasts", 5),
        ("screen_04_ai_assistant.png", "http://localhost:8501/?auth=true&screen=AI%20Assistant", 4),
        ("screen_05_recommendations.png", "http://localhost:8501/?auth=true&screen=Alternative%20Recommendations", 4),
        ("screen_06.png", "http://localhost:8501/?auth=true&screen=Chat%20History%20%26%20Reports", 4),
        ("screen_07.png", "http://localhost:8501/?auth=false&screen=Sign%20In%20%2F%20Keylight%20Access", 3),
    ]

    chrome_options = Options()
    chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--window-size=1600,1050")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--no-sandbox")

    driver = webdriver.Chrome(options=chrome_options)
    try:
        for filename, url, wait_sec in screens:
            target_path = output_dir / filename
            print(f"Navigating to {url} ...")
            driver.get(url)
            time.sleep(wait_sec)
            driver.save_screenshot(str(target_path))
            file_size = target_path.stat().st_size if target_path.exists() else 0
            print(f"Captured: {filename} ({file_size:,} bytes)")
    finally:
        driver.quit()

if __name__ == "__main__":
    capture_all()
