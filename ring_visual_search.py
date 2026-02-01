"""
Ring Visual Search System
A comprehensive visual search system for jewelry e-commerce with advanced image preprocessing
and structural matching capabilities.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from pathlib import Path
import json
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import euclidean
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RingFeatures:
    """Container for ring feature vectors and metadata"""
    ring_id: str
    structural_features: np.ndarray
    shape_descriptor: np.ndarray
    contour_features: np.ndarray
    metadata: Dict
    thumbnail: Optional[np.ndarray] = None


@dataclass
class SearchResult:
    """Container for search results"""
    ring_id: str
    similarity_score: float
    structural_match: float
    shape_match: float
    metadata: Dict
    customizable_attributes: Dict


class ImagePreprocessor:
    """Advanced image preprocessing pipeline for ring images"""
    
    def __init__(self, target_size: Tuple[int, int] = (512, 512)):
        self.target_size = target_size
        
    def remove_noise(self, image: np.ndarray) -> np.ndarray:
        """
        Remove noise using bilateral filtering which preserves edges
        while smoothing uniform regions
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # Apply bilateral filter to reduce noise while preserving edges
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Apply Non-local Means Denoising for better quality
        denoised = cv2.fastNlMeansDenoising(denoised, None, 10, 7, 21)
        
        return denoised
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance image contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
        return enhanced
    
    def normalize_orientation(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Detect and correct ring orientation to standardize alignment
        Returns normalized image and rotation angle
        """
        # Find the ring contour
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return image, 0.0
        
        # Get the largest contour (should be the ring)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Fit an ellipse to get orientation
        if len(largest_contour) >= 5:
            ellipse = cv2.fitEllipse(largest_contour)
            angle = ellipse[2]
            
            # Rotate image to align ring
            center = tuple(np.array(image.shape[1::-1]) / 2)
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            normalized = cv2.warpAffine(image, rot_mat, image.shape[1::-1], 
                                       flags=cv2.INTER_CUBIC)
            
            return normalized, angle
        
        return image, 0.0
    
    def center_and_crop(self, image: np.ndarray) -> np.ndarray:
        """Center the ring in the image and crop to remove excess background"""
        # Threshold to create binary mask
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return image
        
        # Get bounding box of largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Add padding
        padding = 30
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)
        
        # Crop
        cropped = image[y:y+h, x:x+w]
        
        return cropped
    
    def enhance_resolution(self, image: np.ndarray, scale_factor: int = 2) -> np.ndarray:
        """
        Enhance image resolution using super-resolution techniques
        Uses cubic interpolation for upscaling
        """
        height, width = image.shape[:2]
        new_size = (width * scale_factor, height * scale_factor)
        
        # Use cubic interpolation for better quality
        upscaled = cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)
        
        # Apply sharpening kernel
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        sharpened = cv2.filter2D(upscaled, -1, kernel)
        
        return sharpened
    
    def normalize_size(self, image: np.ndarray) -> np.ndarray:
        """Resize image to target size while maintaining aspect ratio"""
        height, width = image.shape[:2]
        target_h, target_w = self.target_size
        
        # Calculate scaling factor
        scale = min(target_w / width, target_h / height)
        new_w, new_h = int(width * scale), int(height * scale)
        
        # Resize
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Create canvas and center image
        canvas = np.zeros(self.target_size, dtype=np.uint8)
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        return canvas
    
    def preprocess(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Complete preprocessing pipeline
        Returns dictionary with processed images at different stages
        """
        results = {'original': image.copy()}
        
        # Step 1: Noise removal
        logger.info("Removing noise...")
        denoised = self.remove_noise(image)
        results['denoised'] = denoised
        
        # Step 2: Contrast enhancement
        logger.info("Enhancing contrast...")
        enhanced = self.enhance_contrast(denoised)
        results['enhanced'] = enhanced
        
        # Step 3: Orientation normalization
        logger.info("Normalizing orientation...")
        normalized, angle = self.normalize_orientation(enhanced)
        results['normalized'] = normalized
        results['rotation_angle'] = angle
        
        # Step 4: Center and crop
        logger.info("Centering and cropping...")
        cropped = self.center_and_crop(normalized)
        results['cropped'] = cropped
        
        # Step 5: Resolution enhancement
        logger.info("Enhancing resolution...")
        enhanced_res = self.enhance_resolution(cropped)
        results['enhanced_resolution'] = enhanced_res
        
        # Step 6: Final normalization
        logger.info("Final size normalization...")
        final = self.normalize_size(enhanced_res)
        results['final'] = final
        
        return results


class RingFeatureExtractor:
    """Extract structural features from ring images, ignoring gemstone variations"""
    
    def __init__(self):
        self.sift = cv2.SIFT_create()
        self.orb = cv2.ORB_create(nfeatures=500)
        
    def extract_structural_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract SIFT features focused on ring structure
        SIFT is rotation and scale invariant
        """
        # Detect and compute SIFT features
        keypoints, descriptors = self.sift.detectAndCompute(image, None)
        
        if descriptors is None:
            return np.zeros((128,), dtype=np.float32)
        
        # Aggregate descriptors using average pooling
        feature_vector = np.mean(descriptors, axis=0)
        
        # Normalize
        feature_vector = feature_vector / (np.linalg.norm(feature_vector) + 1e-7)
        
        return feature_vector
    
    def extract_shape_descriptor(self, image: np.ndarray) -> np.ndarray:
        """
        Extract shape-based features using Hu Moments and contour analysis
        These are invariant to rotation, scale, and translation
        """
        # Find contours
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return np.zeros((7,), dtype=np.float32)
        
        # Get largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Calculate Hu Moments
        moments = cv2.moments(largest_contour)
        hu_moments = cv2.HuMoments(moments).flatten()
        
        # Log transform for better scale
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
        
        return hu_moments
    
    def extract_contour_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract detailed contour features representing ring structure
        """
        # Find contours
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        features = []
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Area
            area = cv2.contourArea(largest_contour)
            features.append(area)
            
            # Perimeter
            perimeter = cv2.arcLength(largest_contour, True)
            features.append(perimeter)
            
            # Circularity
            circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-7)
            features.append(circularity)
            
            # Aspect ratio
            x, y, w, h = cv2.boundingRect(largest_contour)
            aspect_ratio = float(w) / (h + 1e-7)
            features.append(aspect_ratio)
            
            # Extent (ratio of contour area to bounding box area)
            extent = area / (w * h + 1e-7)
            features.append(extent)
            
            # Solidity (ratio of contour area to convex hull area)
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / (hull_area + 1e-7)
            features.append(solidity)
            
            # Approximate polygon
            epsilon = 0.01 * perimeter
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)
            features.append(len(approx))
        else:
            features = [0.0] * 7
        
        return np.array(features, dtype=np.float32)
    
    def extract_texture_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract texture features using Local Binary Patterns
        Helps capture fine structural details
        """
        # Simple LBP implementation
        def lbp_calculate(img, x, y):
            center = img[x, y]
            code = 0
            code |= (img[x-1, y-1] > center) << 7
            code |= (img[x-1, y] > center) << 6
            code |= (img[x-1, y+1] > center) << 5
            code |= (img[x, y+1] > center) << 4
            code |= (img[x+1, y+1] > center) << 3
            code |= (img[x+1, y] > center) << 2
            code |= (img[x+1, y-1] > center) << 1
            code |= (img[x, y-1] > center) << 0
            return code
        
        # Create LBP image
        height, width = image.shape
        lbp_image = np.zeros((height-2, width-2), dtype=np.uint8)
        
        for i in range(1, height-1):
            for j in range(1, width-1):
                lbp_image[i-1, j-1] = lbp_calculate(image, i, j)
        
        # Create histogram
        hist, _ = np.histogram(lbp_image.ravel(), bins=256, range=(0, 256))
        hist = hist.astype(np.float32)
        hist = hist / (np.sum(hist) + 1e-7)
        
        return hist
    
    def extract_all_features(self, image: np.ndarray) -> RingFeatures:
        """Extract all feature types and combine them"""
        # Extract individual features
        structural = self.extract_structural_features(image)
        shape = self.extract_shape_descriptor(image)
        contour = self.extract_contour_features(image)
        
        # Create thumbnail
        thumbnail = cv2.resize(image, (128, 128))
        
        return RingFeatures(
            ring_id="",  # Will be set by the search engine
            structural_features=structural,
            shape_descriptor=shape,
            contour_features=contour,
            metadata={},
            thumbnail=thumbnail
        )


class RingSearchEngine:
    """Main search engine for ring matching"""
    
    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.feature_extractor = RingFeatureExtractor()
        self.catalog: List[RingFeatures] = []
        self.catalog_index: Dict[str, int] = {}
        
    def add_to_catalog(self, ring_id: str, image_path: str, metadata: Dict):
        """Add a ring to the catalog with preprocessing and feature extraction"""
        logger.info(f"Adding ring {ring_id} to catalog...")
        
        # Load image
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Preprocess
        processed = self.preprocessor.preprocess(image)
        final_image = processed['final']
        
        # Extract features
        features = self.feature_extractor.extract_all_features(final_image)
        features.ring_id = ring_id
        features.metadata = metadata
        
        # Add to catalog
        self.catalog.append(features)
        self.catalog_index[ring_id] = len(self.catalog) - 1
        
        logger.info(f"Ring {ring_id} added successfully")
    
    def compute_similarity(self, query_features: RingFeatures, 
                          catalog_features: RingFeatures) -> Tuple[float, float, float]:
        """
        Compute similarity between query and catalog ring
        Returns: (overall_score, structural_match, shape_match)
        """
        # Structural similarity (SIFT features)
        structural_sim = cosine_similarity(
            query_features.structural_features.reshape(1, -1),
            catalog_features.structural_features.reshape(1, -1)
        )[0][0]
        
        # Shape similarity (Hu moments - use Euclidean distance)
        shape_dist = euclidean(query_features.shape_descriptor, 
                              catalog_features.shape_descriptor)
        shape_sim = 1.0 / (1.0 + shape_dist)  # Convert distance to similarity
        
        # Contour similarity
        contour_sim = cosine_similarity(
            query_features.contour_features.reshape(1, -1),
            catalog_features.contour_features.reshape(1, -1)
        )[0][0]
        
        # Weighted combination
        overall_score = (0.5 * structural_sim + 
                        0.3 * shape_sim + 
                        0.2 * contour_sim)
        
        return overall_score, structural_sim, shape_sim
    
    def search(self, query_image_path: str, top_k: int = 5) -> List[SearchResult]:
        """
        Search for similar rings in the catalog
        """
        logger.info(f"Searching for similar rings...")
        
        # Load and preprocess query image
        query_image = cv2.imread(query_image_path, cv2.IMREAD_GRAYSCALE)
        if query_image is None:
            raise ValueError(f"Could not load query image: {query_image_path}")
        
        processed = self.preprocessor.preprocess(query_image)
        final_query = processed['final']
        
        # Extract features
        query_features = self.feature_extractor.extract_all_features(final_query)
        
        # Compare with all catalog entries
        results = []
        for catalog_features in self.catalog:
            overall_score, structural_match, shape_match = self.compute_similarity(
                query_features, catalog_features
            )
            
            result = SearchResult(
                ring_id=catalog_features.ring_id,
                similarity_score=overall_score,
                structural_match=structural_match,
                shape_match=shape_match,
                metadata=catalog_features.metadata,
                customizable_attributes={
                    'gemstone_type': catalog_features.metadata.get('gemstone_type', 'variable'),
                    'gemstone_color': catalog_features.metadata.get('gemstone_color', 'variable'),
                    'gemstone_count': catalog_features.metadata.get('gemstone_count', 'variable'),
                    'metal_type': catalog_features.metadata.get('metal_type', 'customizable')
                }
            )
            results.append(result)
        
        # Sort by similarity score
        results.sort(key=lambda x: x.similarity_score, reverse=True)
        
        return results[:top_k]
    
    def save_catalog(self, filepath: str):
        """Save the catalog to disk"""
        catalog_data = {
            'rings': []
        }
        
        for features in self.catalog:
            ring_data = {
                'ring_id': features.ring_id,
                'structural_features': features.structural_features.tolist(),
                'shape_descriptor': features.shape_descriptor.tolist(),
                'contour_features': features.contour_features.tolist(),
                'metadata': features.metadata
            }
            catalog_data['rings'].append(ring_data)
        
        with open(filepath, 'w') as f:
            json.dump(catalog_data, f, indent=2)
        
        logger.info(f"Catalog saved to {filepath}")
    
    def load_catalog(self, filepath: str):
        """Load catalog from disk"""
        with open(filepath, 'r') as f:
            catalog_data = json.load(f)
        
        self.catalog = []
        self.catalog_index = {}
        
        for ring_data in catalog_data['rings']:
            features = RingFeatures(
                ring_id=ring_data['ring_id'],
                structural_features=np.array(ring_data['structural_features'], dtype=np.float32),
                shape_descriptor=np.array(ring_data['shape_descriptor'], dtype=np.float32),
                contour_features=np.array(ring_data['contour_features'], dtype=np.float32),
                metadata=ring_data['metadata']
            )
            self.catalog.append(features)
            self.catalog_index[features.ring_id] = len(self.catalog) - 1
        
        logger.info(f"Catalog loaded from {filepath}: {len(self.catalog)} rings")


class CustomizationEngine:
    """Handle post-search customization of variable attributes"""
    
    def __init__(self):
        self.available_gemstones = {
            'diamond': {'colors': ['white', 'yellow', 'pink', 'blue']},
            'ruby': {'colors': ['red', 'pink']},
            'sapphire': {'colors': ['blue', 'pink', 'yellow', 'white']},
            'emerald': {'colors': ['green']},
            'amethyst': {'colors': ['purple']},
            'topaz': {'colors': ['blue', 'yellow', 'pink']}
        }
        
        self.available_metals = ['platinum', 'white-gold', 'yellow-gold', 'rose-gold', 'silver']
    
    def get_customization_options(self, base_ring: SearchResult) -> Dict:
        """Get available customization options for a matched ring"""
        return {
            'base_ring_id': base_ring.ring_id,
            'similarity_score': base_ring.similarity_score,
            'gemstone_options': {
                'types': list(self.available_gemstones.keys()),
                'count_range': [1, 20]
            },
            'metal_options': self.available_metals,
            'current_config': base_ring.customizable_attributes
        }
    
    def apply_customization(self, base_ring_id: str, customizations: Dict) -> Dict:
        """Apply customizations and return final configuration"""
        final_config = {
            'base_ring_id': base_ring_id,
            'customizations_applied': customizations,
            'estimated_price': self._estimate_price(customizations),
            'production_time_days': self._estimate_production_time(customizations)
        }
        
        return final_config
    
    def _estimate_price(self, customizations: Dict) -> float:
        """Estimate price based on customizations (simplified)"""
        base_price = 500.0
        
        # Add gemstone cost
        gemstone_type = customizations.get('gemstone_type', 'diamond')
        gemstone_count = customizations.get('gemstone_count', 1)
        
        gemstone_prices = {
            'diamond': 200,
            'ruby': 150,
            'sapphire': 120,
            'emerald': 130,
            'amethyst': 50,
            'topaz': 60
        }
        
        gemstone_cost = gemstone_prices.get(gemstone_type, 100) * gemstone_count
        
        # Add metal cost
        metal_type = customizations.get('metal_type', 'white-gold')
        metal_prices = {
            'platinum': 300,
            'white-gold': 200,
            'yellow-gold': 200,
            'rose-gold': 220,
            'silver': 100
        }
        
        metal_cost = metal_prices.get(metal_type, 200)
        
        return base_price + gemstone_cost + metal_cost
    
    def _estimate_production_time(self, customizations: Dict) -> int:
        """Estimate production time in days"""
        base_days = 7
        
        # More gemstones = more time
        gemstone_count = customizations.get('gemstone_count', 1)
        additional_days = (gemstone_count - 1) * 0.5
        
        return int(base_days + additional_days)


if __name__ == "__main__":
    # Example usage
    print("Ring Visual Search System initialized")
    print("=" * 60)
    
    # Create search engine
    engine = RingSearchEngine()
    
    print("\nSystem components:")
    print("✓ Image Preprocessor (noise removal, enhancement, normalization)")
    print("✓ Feature Extractor (SIFT, shape descriptors, contours)")
    print("✓ Search Engine (similarity matching)")
    print("✓ Customization Engine (variable attributes)")
    
    print("\nReady to process ring images!")