import numpy as np
from brain_tumor_system import BrainTumorEngine

def get_tumor_info(image_path, model_engine):
    """Uses BrainTumorEngine for consistent results."""
    result = model_engine.analyze_scan(image_path)
    if "error" in result:
        return result
    
    # Adapt BrainTumorEngine output to match mainTest.py expectations
    return {
        "has_tumor": result["has_tumor"],
        "size": result["metrics"]["core"],
        "brain_size": np.sum(result["original"] > 10) / 3, # Heuristic brain size
        "location": result["location"],
        "confidence": result["metrics"]["confidence"]
    }

if __name__ == "__main__":
    print("Initializing Brain Tumor Engine...")
    engine = BrainTumorEngine(model_path='/Users/siddhantjaiswal/Downloads/braintumor/Braintumor.keras')

    # Define the two scans to compare
    past_scan = '/Users/siddhantjaiswal/Downloads/braintumor/pred/pred10.jpg' # Example past scan
    current_scan = '/Users/siddhantjaiswal/Downloads/braintumor/pred/pred14.jpg' # Example current scan

    print("\n--- Analyzing Past MRI ---")
    past_data = get_tumor_info(past_scan, engine)
    if past_data.get("error"):
        print(f"Error: {past_data['error']}")
    else:
        print(f"Tumor Found: {past_data['has_tumor']} (Confidence: {past_data.get('confidence', 0):.2%})")
        if past_data['has_tumor']:
            size_pct = (past_data['size'] / past_data['brain_size']) * 100 if 'brain_size' in past_data and past_data['brain_size'] > 0 else 0
            print(f"Tumor Size: {size_pct:.2f}% of brain area")

    print("\n--- Analyzing Current MRI ---")
    current_data = get_tumor_info(current_scan, engine)
    if current_data.get("error"):
        print(f"Error: {current_data['error']}")
    else:
        print(f"Tumor Found: {current_data['has_tumor']} (Confidence: {current_data.get('confidence', 0):.2%})")
        if current_data['has_tumor']:
            size_pct = (current_data['size'] / current_data['brain_size']) * 100 if 'brain_size' in current_data and current_data['brain_size'] > 0 else 0
            print(f"Tumor Size: {size_pct:.2f}% of brain area")
            print(f"Location: {current_data['location']}")

    print("\n--- Growth Comparison ---")
    if not past_data.get("error") and not current_data.get("error"):
        size_past = past_data.get('size', 0)
        size_current = current_data.get('size', 0)
        
        if size_past == 0 and size_current == 0:
            print("Status: Stable (No tumor found in either scan)")
        elif size_past == 0 and size_current > 0:
            curr_pct = (size_current / current_data['brain_size']) * 100 if 'brain_size' in current_data and current_data['brain_size'] > 0 else 0
            print(f"Status: New Tumor Detected ({curr_pct:.2f}% of brain area)")
        elif size_past > 0 and size_current == 0:
            print("Status: Complete Remission (Tumor no longer detected)")
        else:
            # Both have tumors, calculate growth
            diff = size_current - size_past
            percent_change = (diff / size_past) * 100
            
            print(f"Percentage Change: {percent_change:.2f}% relative to past size")
            
            if percent_change > 5:
                print("Clinical Status: Tumor has INCREASED in size (Growth)")
            elif percent_change < -5:
                print("Clinical Status: Tumor has DECREASED in size (Reduction)")
            else:
                print("Clinical Status: Tumor is STABLE (Minimal change)")