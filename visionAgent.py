import json
import base64
import requests
import time
from pathlib import Path
import subprocess
import sys
import os
from typing import Optional, Dict, Any

class OllamaDocumentExtractor:
    """
    Document extractor using Ollama with qwen3-vl:8b model
    Includes setup helper and robust error handling
    """
    
    def __init__(self, model: str = "qwen3-vl:8b", host: str = "localhost", port: int = 11434):
        self.model = model
        self.base_url = f"http://{host}:{port}"
        self.timeout = 300  # 5 minutes timeout for large documents
        
    def check_ollama_running(self) -> bool:
        """Check if Ollama server is running"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def start_ollama(self) -> bool:
        """Attempt to start Ollama server"""
        print("Starting Ollama server...")
        try:
            # Try to start Ollama in background
            import platform
            system = platform.system()
            
            if system == "Windows":
                subprocess.Popen(["ollama", "serve"], 
                               creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                subprocess.Popen(["ollama", "serve"], 
                               stdout=subprocess.PIPE, 
                               stderr=subprocess.PIPE,
                               start_new_session=True)
            
            # Wait for server to start
            for i in range(30):  # Wait up to 30 seconds
                time.sleep(1)
                if self.check_ollama_running():
                    print("Ollama server started successfully")
                    return True
                print(f".", end="", flush=True)
            
            print("\nOllama server failed to start in time")
            return False
            
        except Exception as e:
            print(f"Failed to start Ollama: {e}")
            return False
    
    def check_model_available(self) -> bool:
        """Check if the model is available in Ollama"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m['name'] for m in models]
                
                if self.model in model_names:
                    print(f"Model '{self.model}' is available")
                    return True
                else:
                    print(f"Model '{self.model}' not found")
                    print(f"Available models: {model_names}")
                    return False
            return False
        except:
            return False
    
    def pull_model(self) -> bool:
        """Pull the model from Ollama registry"""
        print(f"Pulling model '{self.model}'...")
        print("This may take several minutes depending on your internet connection...")
        
        try:
            # Use subprocess to pull model
            process = subprocess.Popen(
                ["ollama", "pull", self.model],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True
            )
            
            # Stream output
            while True:
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    print(output.strip())
            
            return process.returncode == 0
            
        except Exception as e:
            print(f"Failed to pull model: {e}")
            return False
    
    def setup(self) -> bool:
        """Complete setup: check Ollama, start if needed, ensure model exists"""
        print("🔧 Setting up Ollama Document Extractor")
        print("=" * 50)
        
        # Check if Ollama is running
        if not self.check_ollama_running():
            print("Ollama server is not running")
            
            # Try to start it
            if not self.start_ollama():
                print("\n💡 Manual setup required:")
                print("1. Open a NEW terminal window")
                print("2. Run: ollama serve")
                print("3. Keep that terminal open")
                print("4. Return here and press Enter to continue")
                input("\nPress Enter after starting Ollama...")
                
                if not self.check_ollama_running():
                    print("Still cannot connect to Ollama")
                    return False
        
        # Check if model exists
        if not self.check_model_available():
            print(f"\nModel '{self.model}' needs to be downloaded")
            choice = input(f"Do you want to download '{self.model}'? (y/n): ")
            if choice.lower() == 'y':
                if not self.pull_model():
                    return False
            else:
                print("Cannot proceed without the model")
                return False
        
        print("\nSetup complete! Ready to extract documents.")
        return True
    
    def extract_document(self, image_path: str, fields: Optional[list] = None) -> Dict[str, Any]:
        """
        Extract document information with confidence scores
        
        Args:
            image_path: Path to document image
            fields: List of fields to extract (uses default if None)
            
        Returns:
            Dictionary with extracted data and confidence scores
        """
        # Default fields if none provided
        if fields is None:
            fields = [
                "document_type",
                "document_number",
                "date",
                "total_amount",
                "currency",
                "issuer",
                "recipient",
                "description"
            ]
        
        # Check if image exists
        if not Path(image_path).exists():
            return {"error": f"Image file not found: {image_path}"}
        
        print(f"\nProcessing: {image_path}")
        print(f"Extracting fields: {fields}")
        
        try:
            # Read and encode image
            with open(image_path, "rb") as f:
                image_b64 = base64.b64encode(f.read()).decode('utf-8')
            
            # Create extraction prompt
            prompt = self._create_extraction_prompt(fields)
            
            # Prepare request
            payload = {
                "model": self.model,
                "prompt": prompt,
                "images": [image_b64],
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 2000
                }
            }
            
            # Send request with progress indicator
            print("Analyzing document (this may take a minute)...")
            start_time = time.time()
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout
            )
            
            elapsed_time = time.time() - start_time
            print(f"Analysis complete in {elapsed_time:.1f} seconds")
            
            if response.status_code != 200:
                return {"error": f"Ollama API error {response.status_code}", "details": response.text[:200]}
            
            # Parse response
            result = response.json()
            response_text = result.get("response", "")
            
            # Parse the JSON response
            return self._parse_response(response_text, fields)
            
        except requests.exceptions.Timeout:
            return {"error": f"Request timeout after {self.timeout} seconds"}
        except requests.exceptions.ConnectionError:
            return {"error": f"Cannot connect to Ollama at {self.base_url}"}
        except Exception as e:
            return {"error": f"Extraction failed: {str(e)}"}
    
    def _create_extraction_prompt(self, fields: list) -> str:
        """Create prompt for document extraction"""
        fields_str = "\n".join([f"- {field}" for field in fields])
        
        return f"""Analyze this document image and extract the following information.

FIELDS TO EXTRACT:
{fields_str}

INSTRUCTIONS:
1. Extract each field's value
2. Assign a confidence score from 0.0 to 1.0 for each field
3. Confidence should reflect how clear and certain the information is
4. If a field cannot be found, use "null" as value and give low confidence (0.1-0.3)

RETURN FORMAT (JSON ONLY):
{{
  "extracted_data": {{
    "field1": "value or null",
    "field2": "value or null"
  }},
  "confidence_scores": {{
    "field1": 0.95,
    "field2": 0.75
  }},
  "document_summary": "brief description"
}}

Now analyze the document and return the JSON:"""
    
    def _parse_response(self, response_text: str, expected_fields: list) -> Dict[str, Any]:
        """Parse the response from Ollama"""
        # Clean the response
        text = response_text.strip()
        
        # Remove markdown code blocks
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        
        try:
            # Try to parse as JSON
            result = json.loads(text)
            
            # Ensure structure
            if "extracted_data" not in result:
                result["extracted_data"] = {}
            if "confidence_scores" not in result:
                result["confidence_scores"] = {}
            
            # Add missing fields with null values
            for field in expected_fields:
                if field not in result["extracted_data"]:
                    result["extracted_data"][field] = None
                if field not in result["confidence_scores"]:
                    result["confidence_scores"][field] = 0.1
            
            # Calculate summary statistics
            scores = []
            extracted_count = 0
            
            for field in expected_fields:
                value = result["extracted_data"].get(field)
                score = result["confidence_scores"].get(field, 0)
                
                if score and isinstance(score, (int, float)):
                    scores.append(float(score))
                
                if value and value != "null" and str(value).strip():
                    extracted_count += 1
            
            avg_confidence = sum(scores) / len(scores) if scores else 0
            low_confidence_fields = [
                field for field in expected_fields 
                if result["confidence_scores"].get(field, 0) < 0.7
            ]
            
            # Add metadata
            result["metadata"] = {
                "extraction_time": time.time(),
                "fields_requested": len(expected_fields),
                "fields_extracted": extracted_count,
                "average_confidence": round(avg_confidence, 3),
                "low_confidence_fields": low_confidence_fields,
                "success_rate": round(extracted_count / len(expected_fields), 3) if expected_fields else 0
            }
            
            return result
            
        except json.JSONDecodeError:
            # If JSON parsing fails, try to extract JSON
            import re
            json_pattern = r'\{.*\}'
            matches = re.findall(json_pattern, text, re.DOTALL)
            
            if matches:
                # Try each match
                for match in matches:
                    try:
                        return self._parse_response(match, expected_fields)
                    except:
                        continue
            
            # If all parsing fails
            return {
                "error": "Could not parse response as JSON",
                "raw_response": text[:500] + "..." if len(text) > 500 else text,
                "extracted_data": {field: None for field in expected_fields},
                "confidence_scores": {field: 0.1 for field in expected_fields},
                "metadata": {
                    "fields_requested": len(expected_fields),
                    "fields_extracted": 0,
                    "average_confidence": 0,
                    "success_rate": 0
                }
            }
    
    def print_results(self, results: Dict[str, Any]):
        """Print results in a readable format"""
        if "error" in results:
            print(f"\nError: {results['error']}")
            return
        
        print("\n" + "=" * 60)
        print("DOCUMENT EXTRACTION RESULTS")
        print("=" * 60)
        
        extracted_data = results.get("extracted_data", {})
        confidence_scores = results.get("confidence_scores", {})
        metadata = results.get("metadata", {})
        
        # Print each field
        for field, value in extracted_data.items():
            confidence = confidence_scores.get(field, 0)
            
            # Format confidence with colors
            if confidence >= 0.8:
                conf_color = "\033[92m"  # Green
                conf_level = "HIGH"
            elif confidence >= 0.5:
                conf_color = "\033[93m"  # Yellow
                conf_level = "MEDIUM"
            else:
                conf_color = "\033[91m"  # Red
                conf_level = "LOW"
            
            # Format value
            if value is None or value == "null":
                value_str = "Not found"
            else:
                value_str = str(value)
                if len(value_str) > 40:
                    value_str = value_str[:37] + "..."
            
            # Print field
            print(f"{field.replace('_', ' ').title():20}: {value_str:40} "
                  f"{conf_color}[{confidence:.2f} {conf_level}]\033[0m")
        
        print("-" * 60)
        
        # Print summary
        print(f"Summary:")
        print(f"  Success Rate: {metadata.get('success_rate', 0):.1%}")
        print(f"  Average Confidence: {metadata.get('average_confidence', 0):.2f}")
        print(f"  Fields Extracted: {metadata.get('fields_extracted', 0)}/{metadata.get('fields_requested', 0)}")
        
        low_conf = metadata.get('low_confidence_fields', [])
        if low_conf:
            print(f"       Low Confidence: {', '.join(low_conf)}")
        
        # Document summary
        if "document_summary" in results:
            print(f"\n  Summary: {results['document_summary']}")
    
    def save_results(self, results: Dict[str, Any], filename: str = "extraction_results.json"):
        """Save results to JSON file"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n Results saved to: {filename}")


# Main application
def main():
    """Main function with user-friendly interface"""
    print("Ollama Document Extractor")
    print("=" * 50)
    
    # Initialize extractor
    extractor = OllamaDocumentExtractor(model="qwen3-vl:8b")
    
    # Setup Ollama
    if not extractor.setup():
        print("\n  Setup failed. Please ensure:")
        print("   1. Ollama is installed (https://ollama.com)")
        print("   2. Run: ollama serve")
        print("   3. Run: ollama pull qwen3-vl:8b")
        return
    
    # Find document images
    print("\n🔍 Looking for document images...")
    image_extensions = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(list(Path('.').glob(f'*{ext}')))
        image_files.extend(list(Path('.').glob(f'*{ext.upper()}')))
    
    if not image_files:
        print(" No image files found in current directory.")
        print("\n  Please:")
        print("   1. Place document images (jpg/png) in this folder")
        print("   2. Or take a photo with your phone and transfer it here")
        print("\n  Quick setup:")
        print("   - Take a photo of a receipt/invoice/document")
        print("   - Transfer to your computer")
        print("   - Place in this folder")
        
        # Ask for image path
        image_path = input("\n📁 Or enter full path to an image file: ").strip()
        if not Path(image_path).exists():
            print(" File not found. Exiting.")
            return
    else:
        print(f" Found {len(image_files)} image file(s):")
        for i, img in enumerate(image_files, 1):
            print(f"   {i}. {img.name}")
        
        # Let user choose
        if len(image_files) == 1:
            image_path = str(image_files[0])
        else:
            choice = input(f"\nSelect image (1-{len(image_files)}) or enter path: ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(image_files):
                image_path = str(image_files[int(choice) - 1])
            else:
                image_path = choice
    
    # Define fields to extract
    print("\n Define what to extract:")
    print("   1. Invoice/Receipt (default)")
    print("   2. ID Document")
    print("   3. Custom fields")
    
    field_choice = input("Select option (1-3) [1]: ").strip() or "1"
    
    if field_choice == "1":
        fields = [
            "document_type",
            "document_number",
            "date",
            "total_amount",
            "currency",
            "vendor_name",
            "vendor_address",
            "customer_name",
            "tax_amount",
            "payment_method"
        ]
    elif field_choice == "2":
        fields = [
            "document_type",
            "id_number",
            "full_name",
            "date_of_birth",
            "issue_date",
            "expiry_date",
            "issuing_authority",
            "nationality",
            "address"
        ]
    else:
        print("\n Enter fields to extract (comma-separated):")
        print("   Example: invoice_number, date, total, vendor")
        custom_fields = input("Fields: ").strip()
        fields = [f.strip() for f in custom_fields.split(',')]
    
    print(f"\n Will extract: {fields}")
    
    # Extract document
    results = extractor.extract_document(image_path, fields)
    
    # Display results
    extractor.print_results(results)
    
    # Save results
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_file = f"document_extraction_{timestamp}.json"
    extractor.save_results(results, output_file)
    
    print("\n" + "=" * 50)
    print(" Extraction Complete!")
    print("=" * 50)
    print("\n Next steps:")
    print(f"   1. View full results: {output_file}")
    print("   2. Process another document: Run script again")
    print("   3. Try different fields: Edit the script")


# Simple test function
def simple_test():
    """Quick test without all the setup prompts"""
    print(" Quick Test Mode")
    
    extractor = OllamaDocumentExtractor()
    
    # Check if Ollama is running
    if not extractor.check_ollama_running():
        print(" Ollama is not running. Please run: ollama serve")
        return
    
    # Check for any image
    for test_img in ["BIRTHCERTIFICATE.jpg"]:
        if Path(test_img).exists():
            print(f" Found: {test_img}")
            
            # Simple extraction
            fields = ["document_type", "date", "total_amount", "description"]
            results = extractor.extract_document(test_img, fields)
            
            if "error" not in results:
                print("\n Test successful!")
                print(f"  Extracted {results['metadata']['fields_extracted']} fields")
                print(f"  Average confidence: {results['metadata']['average_confidence']:.2f}")
            else:
                print(f"\n Error: {results['error']}")
            
            break
    else:
        print(" No test image found.")
        print(" Place a jpg/png file in this folder and run again.")


if __name__ == "__main__":
    # Check command line arguments
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract document information using Ollama")
    parser.add_argument("--test", action="store_true", help="Run quick test")
    parser.add_argument("--image", type=str, help="Path to image file")
    parser.add_argument("--simple", action="store_true", help="Use simple mode")
    
    args = parser.parse_args()
    
    if args.test:
        simple_test()
    elif args.image:
        # Quick extraction for specific image
        extractor = OllamaDocumentExtractor()
        if extractor.setup():
            fields = ["document_type", "date", "total", "from", "to"]
            results = extractor.extract_document(args.image, fields)
            extractor.print_results(results)
            extractor.save_results(results, "output.json")
    elif args.simple:
        # Simple interactive mode
        main()
    else:
        # Show options
        print(" Ollama Document Extractor")
        print("\nOptions:")
        print("  1. Full interactive mode (python visionAgent.py --simple)")
        print("  2. Quick test (python visionAgent.py --test)")
        print("  3. Process specific image (python visionAgent.py --image path/to/image.jpg)")
        print("\nRecommended: python visionAgent.py --simple")