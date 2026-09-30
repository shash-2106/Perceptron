import os
import requests

class CosmosClient:
    """
    Client for build.nvidia.com with fallback mock mode for testing without API keys.
    """
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("COSMOS_API_KEY")
        self.mock_mode = not bool(self.api_key)
        self.endpoint = "https://build.nvidia.com/api/v1/cosmos"
        
    def generate(self, prompt, **kwargs):
        if self.mock_mode:
            print(f"[Mock Mode] Generating dummy response for prompt: {prompt}")
            return {"status": "success", "data": "mock_generated_image_data"}
            
        headers = {"Authorization": f"Bearer {self.api_key}"}
        # Actual API call would go here
        return {"status": "success", "data": "generated_image_data"}
