from ultralytics import YOLO
import torch
import os
import time

def train_yolo():
    # Create output directory
    os.makedirs('models', exist_ok=True)
    
    # Check CUDA availability
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda:0':
        torch.cuda.empty_cache()  # Clear CUDA cache
    
    print(f"Starting training on device: {device}")
    
    # Load YOLOv5s as starting point
    print("Loading YOLOv5s model...")
    model = YOLO('yolov5s.pt')
    
    # Use data.yaml from root directory
    data_yaml = os.path.join(os.path.dirname(__file__), 'data.yaml')
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Could not find {data_yaml}")
    
    print(f"Using dataset config: {data_yaml}")
    print(f"Make sure your dataset structure matches the paths in {data_yaml}")
    
    # Train the model with CPU-optimized settings
    try:
        print("Starting training process...")
        print("Note: Training will save checkpoints every 5 epochs")
        
        results = model.train(
            data=data_yaml,
            epochs=20,  # Start with fewer epochs for testing
            imgsz=640,
            batch=2,  # Very small batch size for CPU
            name='acne_detector_test',
            device=device,
            project='runs',
            workers=1,  # Minimal workers for CPU
            optimizer='Adam',
            cache='disk',  # Use disk cache instead of RAM
            patience=10,  # Early stopping if no improvement
            save_period=5,  # Save every 5 epochs
            verbose=True,
            exist_ok=True  # Overwrite existing runs
        )
        
        print("Training completed successfully!")
        
        # Save the best model
        best_model_path = results.best
        if best_model_path and os.path.exists(best_model_path):
            # Copy the best model to models folder
            import shutil
            shutil.copy2(best_model_path, 'models/acne.pt')
            print(f"Best model saved to: models/acne.pt")
        else:
            # Save the current model
            model.save('models/acne.pt')
            print("Model saved to: models/acne.pt")
            
    except Exception as e:
        print(f"Training failed with error: {e}")
        print("Trying to save current model state...")
        try:
            # Save whatever we have
            model.save('models/acne_partial.pt')
            print("Partial model saved to: models/acne_partial.pt")
            
            # Also try to save the last checkpoint if it exists
            last_checkpoint = 'runs/acne_detector_test/weights/last.pt'
            if os.path.exists(last_checkpoint):
                shutil.copy2(last_checkpoint, 'models/acne.pt')
                print("Last checkpoint copied to: models/acne.pt")
                
        except Exception as save_error:
            print(f"Could not save model: {save_error}")

if __name__ == '__main__':
    print(f"Using device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    start_time = time.time()
    train_yolo()
    end_time = time.time()
    
    print(f"Total execution time: {end_time - start_time:.2f} seconds")
