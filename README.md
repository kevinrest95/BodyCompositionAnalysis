# Body Composition Analyzer

A privacy-focused application for visualizing and comparing body composition changes over time using computer vision. The app runs entirely locally on your machine, ensuring your photos never leave your computer.

## Features

- **Privacy-First**: All processing happens locally - no image data is uploaded to any server
- **Advanced Computer Vision**: Utilizes MediaPipe and Segment Anything Model (SAM) for accurate body segmentation
- **Comprehensive Analysis**:
  - Side-by-side image comparison
  - Contour overlay visualization
  - Heatmap of body changes
  - Region-specific metrics
  - Confidence scores for all measurements
- **Export Options**: Save results as PNG or PDF reports

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/body-comp-analyzer.git
   cd body-comp-analyzer
   ```

2. **Create and activate a virtual environment (recommended)**:
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Note: The first time you run the app, it will download the SAM model weights (about 2.4GB).

## Usage

1. **Prepare your images**:
   - Take two full-body photos with similar lighting and pose
   - Wear form-fitting clothing for best results
   - Stand about 2-3 meters from the camera
   - Keep the camera at chest height

2. **Run the application**:
   ```bash
   streamlit run app.py
   ```

3. **In the web interface**:
   - Upload your "before" and "after" images
   - Adjust settings in the sidebar if needed
   - Click "Analyze Progress" to process the images
   - View the results and export them if desired

## How It Works

The application uses a multi-stage pipeline to analyze body composition changes:

1. **Pose Detection**: Uses MediaPipe to detect body keypoints
2. **Body Segmentation**: Employs SAM (Segment Anything Model) for precise body segmentation
3. **Image Alignment**: Aligns the two images based on keypoints for accurate comparison
4. **Region Analysis**: Divides the body into regions and calculates changes
5. **Visualization**: Generates comparison views and metrics

## Privacy

This application is designed with privacy in mind:
- All processing happens locally on your computer
- No images or data are uploaded to any server
- No internet connection is required after initial setup

## Troubleshooting

### Common Issues

1. **Model download fails**:
   - Check your internet connection
   - Ensure you have sufficient disk space (at least 3GB free)
   - Try downloading the model manually from the [SAM repository](https://github.com/facebookresearch/segment-anything)

2. **Pose detection fails**:
   - Ensure your full body is visible in the images
   - Try different lighting conditions
   - Make sure you're not wearing loose clothing that obscures your body shape

3. **Performance is slow**:
   - The app works best with a dedicated GPU
   - For CPU-only systems, processing may take 10-30 seconds per image
   - Close other memory-intensive applications

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything) by Meta Research
- [MediaPipe](https://google.github.io/mediapipe/) by Google
- [Streamlit](https://streamlit.io/) for the web interface

## Sample Images

Place your test images in the `samples/` directory. The app includes example images to demonstrate the functionality.
