"""
Jewelry Store Backend - Flask Application
Complete backend with visual search, catalog management, and shopping cart
"""

from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import json
import cv2
import numpy as np
from pathlib import Path
import base64
from datetime import datetime
import uuid
import sqlite3
from ring_visual_search import RingSearchEngine, CustomizationEngine
import logging

# Initialize Flask app
app = Flask(__name__, 
            static_folder='../frontend/static',
            template_folder='../frontend/templates')
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['CATALOG_IMAGES'] = 'catalog_images'
app.config['DATABASE'] = 'jewelry_store.db'
app.config['CATALOG_JSON'] = 'catalog.json'

# Ensure directories exist
for folder in [app.config['UPLOAD_FOLDER'], app.config['CATALOG_IMAGES']]:
    Path(folder).mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize search engine
search_engine = RingSearchEngine()
customizer = CustomizationEngine()

# Allowed extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_db():
    """Get database connection"""
    db = sqlite3.connect(app.config['DATABASE'])
    db.row_factory = sqlite3.Row
    return db

def init_db():
    """Initialize database with tables"""
    db = get_db()
    cursor = db.cursor()
    
    # Rings table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS rings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ring_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            description TEXT,
            base_price REAL NOT NULL,
            gemstone_type TEXT,
            gemstone_count INTEGER,
            gemstone_color TEXT,
            metal_type TEXT,
            image_path TEXT NOT NULL,
            stock_quantity INTEGER DEFAULT 10,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            featured BOOLEAN DEFAULT 0
        )
    ''')
    
    # Orders table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id TEXT UNIQUE NOT NULL,
            customer_name TEXT NOT NULL,
            customer_email TEXT NOT NULL,
            customer_phone TEXT,
            total_price REAL NOT NULL,
            status TEXT DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Order items table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS order_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id TEXT NOT NULL,
            ring_id TEXT NOT NULL,
            customizations TEXT,
            price REAL NOT NULL,
            quantity INTEGER DEFAULT 1,
            FOREIGN KEY (order_id) REFERENCES orders (order_id),
            FOREIGN KEY (ring_id) REFERENCES rings (ring_id)
        )
    ''')
    
    db.commit()
    db.close()
    logger.info("Database initialized")

def load_catalog_to_search_engine():
    """Load all rings from database into search engine"""
    if os.path.exists(app.config['CATALOG_JSON']):
        search_engine.load_catalog(app.config['CATALOG_JSON'])
        logger.info(f"Loaded {len(search_engine.catalog)} rings from catalog")
    else:
        logger.warning("No catalog file found. Will build from database.")

# Initialize database on startup
init_db()
load_catalog_to_search_engine()


# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/admin')
def admin():
    """Serve the admin page"""
    return render_template('admin.html')

# ============================================================================
# CATALOG MANAGEMENT ROUTES
# ============================================================================

@app.route('/api/rings', methods=['GET'])
def get_all_rings():
    """Get all rings from catalog"""
    try:
        db = get_db()
        cursor = db.cursor()
        
        # Get query parameters
        featured = request.args.get('featured', type=int)
        limit = request.args.get('limit', type=int)
        
        query = 'SELECT * FROM rings WHERE 1=1'
        params = []
        
        if featured is not None:
            query += ' AND featured = ?'
            params.append(featured)
        
        query += ' ORDER BY created_at DESC'
        
        if limit:
            query += ' LIMIT ?'
            params.append(limit)
        
        cursor.execute(query, params)
        rings = cursor.fetchall()
        
        result = []
        for ring in rings:
            result.append({
                'ring_id': ring['ring_id'],
                'name': ring['name'],
                'description': ring['description'],
                'base_price': ring['base_price'],
                'gemstone_type': ring['gemstone_type'],
                'gemstone_count': ring['gemstone_count'],
                'gemstone_color': ring['gemstone_color'],
                'metal_type': ring['metal_type'],
                'image_url': f"/api/images/{ring['ring_id']}",
                'stock_quantity': ring['stock_quantity'],
                'featured': bool(ring['featured'])
            })
        
        db.close()
        return jsonify({'success': True, 'rings': result, 'total': len(result)}), 200
        
    except Exception as e:
        logger.error(f"Error getting rings: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/rings/<ring_id>', methods=['GET'])
def get_ring(ring_id):
    """Get single ring details"""
    try:
        db = get_db()
        cursor = db.cursor()
        cursor.execute('SELECT * FROM rings WHERE ring_id = ?', (ring_id,))
        ring = cursor.fetchone()
        db.close()
        
        if not ring:
            return jsonify({'success': False, 'error': 'Ring not found'}), 404
        
        result = {
            'ring_id': ring['ring_id'],
            'name': ring['name'],
            'description': ring['description'],
            'base_price': ring['base_price'],
            'gemstone_type': ring['gemstone_type'],
            'gemstone_count': ring['gemstone_count'],
            'gemstone_color': ring['gemstone_color'],
            'metal_type': ring['metal_type'],
            'image_url': f"/api/images/{ring['ring_id']}",
            'stock_quantity': ring['stock_quantity'],
            'featured': bool(ring['featured'])
        }
        
        return jsonify({'success': True, 'ring': result}), 200
        
    except Exception as e:
        logger.error(f"Error getting ring: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/images/<ring_id>', methods=['GET'])
def get_image(ring_id):
    """Serve ring image"""
    try:
        db = get_db()
        cursor = db.cursor()
        cursor.execute('SELECT image_path FROM rings WHERE ring_id = ?', (ring_id,))
        result = cursor.fetchone()
        db.close()
        
        if not result:
            return jsonify({'error': 'Image not found'}), 404
        
        image_path = result['image_path']
        directory = os.path.dirname(image_path)
        filename = os.path.basename(image_path)
        
        return send_from_directory(directory, filename)
        
    except Exception as e:
        logger.error(f"Error serving image: {str(e)}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# VISUAL SEARCH ROUTES
# ============================================================================

@app.route('/api/search/visual', methods=['POST'])
def visual_search():
    """Visual search endpoint - upload image and find similar rings"""
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No selected file'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'Invalid file type'}), 400
        
        # Get parameters
        top_k = int(request.form.get('top_k', 10))
        min_score = float(request.form.get('min_score', 0.3))
        
        # Save uploaded file
        filename = secure_filename(f"{uuid.uuid4()}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        logger.info(f"Searching for similar rings to uploaded image: {filename}")
        
        # Perform search
        results = search_engine.search(filepath, top_k=top_k)
        
        # Filter by minimum score
        results = [r for r in results if r.similarity_score >= min_score]
        
        # Get ring details from database
        db = get_db()
        cursor = db.cursor()
        
        formatted_results = []
        for result in results:
            cursor.execute('SELECT * FROM rings WHERE ring_id = ?', (result.ring_id,))
            ring = cursor.fetchone()
            
            if ring:
                formatted_results.append({
                    'ring_id': ring['ring_id'],
                    'name': ring['name'],
                    'description': ring['description'],
                    'base_price': ring['base_price'],
                    'gemstone_type': ring['gemstone_type'],
                    'gemstone_count': ring['gemstone_count'],
                    'gemstone_color': ring['gemstone_color'],
                    'metal_type': ring['metal_type'],
                    'image_url': f"/api/images/{ring['ring_id']}",
                    'stock_quantity': ring['stock_quantity'],
                    'similarity_score': float(result.similarity_score),
                    'match_percentage': round(float(result.similarity_score) * 100, 1),
                    'structural_match': float(result.structural_match),
                    'shape_match': float(result.shape_match)
                })
        
        db.close()
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'results': formatted_results,
            'total': len(formatted_results)
        }), 200
        
    except Exception as e:
        logger.error(f"Error during visual search: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================================================
# CUSTOMIZATION ROUTES
# ============================================================================

@app.route('/api/customize/options', methods=['POST'])
def get_customization_options():
    """Get customization options for a ring"""
    try:
        data = request.get_json()
        ring_id = data.get('ring_id')
        
        if not ring_id:
            return jsonify({'success': False, 'error': 'ring_id required'}), 400
        
        # Get ring from database
        db = get_db()
        cursor = db.cursor()
        cursor.execute('SELECT * FROM rings WHERE ring_id = ?', (ring_id,))
        ring = cursor.fetchone()
        db.close()
        
        if not ring:
            return jsonify({'success': False, 'error': 'Ring not found'}), 404
        
        # Get customization options
        options = {
            'gemstone_types': list(customizer.available_gemstones.keys()),
            'gemstone_colors': {},
            'metal_types': customizer.available_metals,
            'gemstone_count_range': [1, 20],
            'current_config': {
                'gemstone_type': ring['gemstone_type'],
                'gemstone_color': ring['gemstone_color'],
                'gemstone_count': ring['gemstone_count'],
                'metal_type': ring['metal_type']
            }
        }
        
        # Add colors for each gemstone type
        for gem_type, details in customizer.available_gemstones.items():
            options['gemstone_colors'][gem_type] = details['colors']
        
        return jsonify({'success': True, 'options': options}), 200
        
    except Exception as e:
        logger.error(f"Error getting customization options: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/customize/calculate', methods=['POST'])
def calculate_customization():
    """Calculate price for customized ring"""
    try:
        data = request.get_json()
        ring_id = data.get('ring_id')
        customizations = data.get('customizations', {})
        
        if not ring_id:
            return jsonify({'success': False, 'error': 'ring_id required'}), 400
        
        # Get base ring
        db = get_db()
        cursor = db.cursor()
        cursor.execute('SELECT base_price FROM rings WHERE ring_id = ?', (ring_id,))
        ring = cursor.fetchone()
        db.close()
        
        if not ring:
            return jsonify({'success': False, 'error': 'Ring not found'}), 404
        
        # Calculate customization
        final_config = customizer.apply_customization(ring_id, customizations)
        
        # Override base price with actual ring price
        gemstone_prices = {
            'diamond': 200, 'ruby': 150, 'sapphire': 120,
            'emerald': 130, 'amethyst': 50, 'topaz': 60
        }
        metal_prices = {
            'platinum': 300, 'white-gold': 200, 'yellow-gold': 200,
            'rose-gold': 220, 'silver': 100
        }
        
        gemstone_cost = gemstone_prices.get(customizations.get('gemstone_type', 'diamond'), 100) * customizations.get('gemstone_count', 1)
        metal_cost = metal_prices.get(customizations.get('metal_type', 'white-gold'), 200)
        total_price = ring['base_price'] + gemstone_cost + metal_cost
        
        return jsonify({
            'success': True,
            'customizations': customizations,
            'estimated_price': total_price,
            'production_time_days': final_config['production_time_days']
        }), 200
        
    except Exception as e:
        logger.error(f"Error calculating customization: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================================================
# ORDER ROUTES
# ============================================================================

@app.route('/api/orders', methods=['POST'])
def create_order():
    """Create a new order"""
    try:
        data = request.get_json()
        
        # Validate required fields
        required = ['customer_name', 'customer_email', 'items']
        if not all(field in data for field in required):
            return jsonify({'success': False, 'error': 'Missing required fields'}), 400
        
        # Generate order ID
        order_id = f"ORD-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"
        
        # Calculate total price
        total_price = sum(item['price'] * item.get('quantity', 1) for item in data['items'])
        
        # Insert order
        db = get_db()
        cursor = db.cursor()
        
        cursor.execute('''
            INSERT INTO orders (order_id, customer_name, customer_email, customer_phone, total_price)
            VALUES (?, ?, ?, ?, ?)
        ''', (order_id, data['customer_name'], data['customer_email'], 
              data.get('customer_phone', ''), total_price))
        
        # Insert order items
        for item in data['items']:
            cursor.execute('''
                INSERT INTO order_items (order_id, ring_id, customizations, price, quantity)
                VALUES (?, ?, ?, ?, ?)
            ''', (order_id, item['ring_id'], json.dumps(item.get('customizations', {})),
                  item['price'], item.get('quantity', 1)))
        
        db.commit()
        db.close()
        
        logger.info(f"Order created: {order_id}")
        
        return jsonify({
            'success': True,
            'order_id': order_id,
            'total_price': total_price,
            'message': 'Order placed successfully'
        }), 201
        
    except Exception as e:
        logger.error(f"Error creating order: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/orders/<order_id>', methods=['GET'])
def get_order(order_id):
    """Get order details"""
    try:
        db = get_db()
        cursor = db.cursor()
        
        cursor.execute('SELECT * FROM orders WHERE order_id = ?', (order_id,))
        order = cursor.fetchone()
        
        if not order:
            db.close()
            return jsonify({'success': False, 'error': 'Order not found'}), 404
        
        cursor.execute('SELECT * FROM order_items WHERE order_id = ?', (order_id,))
        items = cursor.fetchall()
        
        db.close()
        
        result = {
            'order_id': order['order_id'],
            'customer_name': order['customer_name'],
            'customer_email': order['customer_email'],
            'customer_phone': order['customer_phone'],
            'total_price': order['total_price'],
            'status': order['status'],
            'created_at': order['created_at'],
            'items': [{
                'ring_id': item['ring_id'],
                'customizations': json.loads(item['customizations']) if item['customizations'] else {},
                'price': item['price'],
                'quantity': item['quantity']
            } for item in items]
        }
        
        return jsonify({'success': True, 'order': result}), 200
        
    except Exception as e:
        logger.error(f"Error getting order: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================================================
# ADMIN ROUTES
# ============================================================================

@app.route('/api/admin/build-catalog', methods=['POST'])
def build_catalog():
    """Build catalog from images folder - ADMIN ONLY"""
    try:
        data = request.get_json()
        images_folder = data.get('images_folder', 'catalog_images')
        
        if not os.path.exists(images_folder):
            return jsonify({'success': False, 'error': f'Folder {images_folder} not found'}), 404
        
        # Get all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(Path(images_folder).glob(ext))
        
        logger.info(f"Found {len(image_files)} images in {images_folder}")
        
        db = get_db()
        cursor = db.cursor()
        
        added_count = 0
        for idx, img_path in enumerate(image_files, 1):
            ring_id = f"RING-{idx:03d}"
            
            # Check if already exists
            cursor.execute('SELECT ring_id FROM rings WHERE ring_id = ?', (ring_id,))
            if cursor.fetchone():
                logger.info(f"Ring {ring_id} already exists, skipping")
                continue
            
            # Default metadata
            metadata = {
                'name': f"Ring Design {idx}",
                'description': f"Beautiful handcrafted ring design",
                'base_price': 500 + (idx % 10) * 100,  # Vary prices
                'gemstone_type': ['diamond', 'ruby', 'sapphire', 'emerald'][idx % 4],
                'gemstone_count': 1 + (idx % 5),
                'gemstone_color': 'white',
                'metal_type': ['white-gold', 'yellow-gold', 'platinum', 'rose-gold'][idx % 4],
                'stock_quantity': 10
            }
            
            # Insert into database
            cursor.execute('''
                INSERT INTO rings (ring_id, name, description, base_price, gemstone_type,
                                 gemstone_count, gemstone_color, metal_type, image_path, stock_quantity)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (ring_id, metadata['name'], metadata['description'], metadata['base_price'],
                  metadata['gemstone_type'], metadata['gemstone_count'], metadata['gemstone_color'],
                  metadata['metal_type'], str(img_path), metadata['stock_quantity']))
            
            # Add to search engine
            search_engine.add_to_catalog(ring_id, str(img_path), metadata)
            added_count += 1
            
            logger.info(f"Added {ring_id} ({added_count}/{len(image_files)})")
        
        db.commit()
        db.close()
        
        # Save search engine catalog
        search_engine.save_catalog(app.config['CATALOG_JSON'])
        
        return jsonify({
            'success': True,
            'message': f'Catalog built successfully',
            'total_images': len(image_files),
            'added': added_count
        }), 200
        
    except Exception as e:
        logger.error(f"Error building catalog: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/admin/stats', methods=['GET'])
def get_stats():
    """Get statistics - ADMIN ONLY"""
    try:
        db = get_db()
        cursor = db.cursor()
        
        cursor.execute('SELECT COUNT(*) as count FROM rings')
        rings_count = cursor.fetchone()['count']
        
        cursor.execute('SELECT COUNT(*) as count FROM orders')
        orders_count = cursor.fetchone()['count']
        
        cursor.execute('SELECT SUM(total_price) as total FROM orders WHERE status != "cancelled"')
        total_revenue = cursor.fetchone()['total'] or 0
        
        db.close()
        
        return jsonify({
            'success': True,
            'stats': {
                'total_rings': rings_count,
                'total_orders': orders_count,
                'total_revenue': total_revenue,
                'catalog_loaded': len(search_engine.catalog)
            }
        }), 200
        
    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({'success': False, 'error': 'File too large. Maximum size is 16MB'}), 413

@app.errorhandler(404)
def not_found(error):
    return jsonify({'success': False, 'error': 'Resource not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({'success': False, 'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("=" * 80)
    print("JEWELRY STORE BACKEND")
    print("=" * 80)
    print("\nStarting server on http://0.0.0.0:5000")
    print("\nEndpoints:")
    print("  Frontend:")
    print("    GET  /                    - Main store page")
    print("    GET  /admin               - Admin panel")
    print("\n  API:")
    print("    GET  /api/rings           - Get all rings")
    print("    GET  /api/rings/<id>      - Get ring details")
    print("    POST /api/search/visual   - Visual search")
    print("    POST /api/customize/*     - Customization")
    print("    POST /api/orders          - Create order")
    print("    POST /api/admin/*         - Admin functions")
    print("=" * 80)
    
    app.run(host='0.0.0.0', port=5000, debug=True)