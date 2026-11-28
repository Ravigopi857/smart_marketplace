"""
Fixtures and data generation for 20 hand-trace records, 1000-product catalogue,
and seeded event stream.
"""
from __future__ import annotations
import math
import random
import re
from typing import List, Dict, Tuple, Optional
from smart_marketplace.core.models import Product, Event

EMBEDDING_DIM = 32

# Predefined semantic vocabulary for deterministic embedding projection
SEMANTIC_KEYWORDS = [
    "lightweight", "slim", "portable", "laptop", "notebook", "computer",
    "programming", "coding", "developer", "software", "python", "fast",
    "performance", "processor", "ram", "ssd", "display", "screen",
    "keyboard", "mechanical", "mouse", "wireless", "monitor", "audio",
    "headphones", "sound", "smart", "office", "desk", "power", "battery",
    "budget", "durable"
]

def generate_text_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    """
    Generate deterministic normalized dense embedding based on keyword semantics
    and character 3-gram hashing for out-of-vocabulary words.
    Ensures 'lightweight laptop for programming' has high cosine similarity
    with developer laptops.
    """
    vec = [0.0] * dim
    words = re.findall(r'[a-zA-Z0-9]+', text.lower())
    if not words:
        return [1.0 / math.sqrt(dim)] * dim

    for w in words:
        # Check semantic keywords
        matched = False
        for i, kw in enumerate(SEMANTIC_KEYWORDS):
            if kw in w or w in kw:
                vec[i % dim] += 2.5
                matched = True
        # Character 3-gram projection for vocabulary coverage
        for j in range(len(w) - 2):
            trigram = w[j:j+3]
            h = hash(trigram) % dim
            vec[h] += 0.8
        if not matched:
            h = hash(w) % dim
            vec[h] += 0.5

    # L2 normalize
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 1e-9:
        vec = [round(x / norm, 5) for x in vec]
    else:
        vec = [1.0 / math.sqrt(dim)] * dim
    return vec


def get_20_hand_trace_products() -> List[Product]:
    """
    The canonical 20 hand-trace products specified in the syllabus.
    Includes:
    - Target matches: lightweight programming laptops under 60,000 INR in stock.
    - Non-matches by price (over 60,000 INR).
    - Non-matches by stock (stock == 0).
    - Non-matches by category (accessories, books, monitors).
    - Duplicate pairs (identical and near-duplicate listings for duplicate detection).
    """
    raw_specs = [
        # 1. Target match 1
        ("P001", "ThinkBook 14 Lightweight Laptop",
         "Ultra-portable 14-inch laptop with 16GB RAM, fast AMD Ryzen 5, ideal for Python programming and software engineering.",
         "Electronics/Computers/Laptops", 54999.0, 15, 1),

        # 2. Target match 2
        ("P002", "Acer Swift 3 Slim Laptop for Coding",
         "Lightweight 1.2kg ultrabook, Intel Core i5, 512GB NVMe SSD, backlit keyboard for developer productivity.",
         "Electronics/Computers/Laptops", 58999.0, 8, 1),

        # 3. Target match 3
        ("P003", "ASUS VivoBook 15 Developer Edition",
         "Slim and lightweight portable laptop, 16GB memory, 512GB SSD, reliable battery for programming on the go.",
         "Electronics/Computers/Laptops", 48500.0, 20, 1),

        # 4. Out-of-budget laptop (Price > 60000)
        ("P004", "MacBook Air M2 Lightweight Programming Laptop",
         "Apple M2 chip, 8-core CPU, 256GB SSD, premium lightweight laptop favored by software developers worldwide.",
         "Electronics/Computers/Laptops", 92900.0, 10, 1),

        # 5. Out-of-budget workstation (Price > 60000)
        ("P005", "Dell XPS 13 Ultra-Lightweight Developer Machine",
         "13.4-inch FHD+, Intel Evo i7, 16GB RAM, top-tier performance for full-stack software development.",
         "Electronics/Computers/Laptops", 115000.0, 5, 1),

        # 6. Out-of-stock target candidate (Stock = 0)
        ("P006", "Lenovo IdeaPad Slim 3 Coding Laptop",
         "Lightweight laptop for students and entry-level programming, AMD Ryzen 3, 8GB RAM, 512GB SSD.",
         "Electronics/Computers/Laptops", 42000.0, 0, 1),

        # 7. Budget laptop under 60000
        ("P007", "HP 15s Portable Student Laptop",
         "Everyday lightweight computing notebook, Intel Core i3, 8GB RAM, 512GB SSD for basic programming and office work.",
         "Electronics/Computers/Laptops", 38990.0, 25, 1),

        # 8. Exact Duplicate of P002 (Same title & description, different seller import ID)
        ("P008", "Acer Swift 3 Slim Laptop for Coding",
         "Lightweight 1.2kg ultrabook, Intel Core i5, 512GB NVMe SSD, backlit keyboard for developer productivity.",
         "Electronics/Computers/Laptops", 58999.0, 4, 1),

        # 9. Near-duplicate of P001 (Minor word change / spam duplicate)
        ("P009", "ThinkBook 14 Lightweight Laptop - Best Price",
         "Ultra-portable 14-inch laptop with 16GB RAM, fast AMD Ryzen 5, ideal for Python programming and software engineering! Special discount offer.",
         "Electronics/Computers/Laptops", 54500.0, 6, 1),

        # 10. Heavy Gaming Laptop (Not lightweight, above 60000)
        ("P010", "ASUS TUF Heavy Gaming Laptop 15.6-inch",
         "Heavyweight rugged high-performance gaming laptop with RTX 3050, 16GB RAM, 2.3kg chassis.",
         "Electronics/Computers/Laptops", 64999.0, 12, 1),

        # 11. Mechanical Keyboard (Electronics/Accessories)
        ("P011", "Keychron K2 Wireless Mechanical Keyboard",
         "Compact 75% layout, hot-swappable Gateron Brown switches for software programmers and typists.",
         "Electronics/Accessories/Keyboards", 7499.0, 30, 1),

        # 12. Developer Mouse (Electronics/Accessories)
        ("P012", "Logitech MX Master 3S Wireless Mouse",
         "Ergonomic quiet click mouse with MagSpeed electromagnetic scrolling, ideal for programming workstations.",
         "Electronics/Accessories/Mice", 8995.0, 40, 1),

        # 13. High-res Monitor (Electronics/Displays)
        ("P013", "Dell UltraSharp 27-inch 4K Monitor",
         "IPS panel, 99% sRGB, USB-C 90W power delivery, perfect dual display setup for software engineering.",
         "Electronics/Displays/Monitors", 46999.0, 14, 1),

        # 14. Ergonomic Laptop Stand (Electronics/Accessories)
        ("P014", "Aluminum Portable Folding Laptop Stand",
         "Lightweight adjustable cooling riser for 13 to 16 inch laptops, ergonomic desk setup.",
         "Electronics/Accessories/Stands", 1299.0, 100, 1),

        # 15. Programming Book (Books/Education)
        ("P015", "Algorithm Engineering in Python Handbook",
         "Comprehensive practical guide to algorithms, cache-oblivious data structures, and streaming systems.",
         "Books/Education/ComputerScience", 899.0, 50, 1),

        # 16. Wireless Noise Cancelling Headphones (Electronics/Audio)
        ("P016", "Sony WH-1000XM5 Noise Cancelling Headphones",
         "Industry-leading noise cancellation, crystal clear hands-free calling, 30-hour battery for focused coding sessions.",
         "Electronics/Audio/Headphones", 26990.0, 18, 1),

        # 17. Budget Wireless Earbuds (Electronics/Audio)
        ("P017", "Boat Airdopes True Wireless Earbuds",
         "Lightweight pocket-sized Bluetooth earbuds with deep bass and IPX4 water resistance.",
         "Electronics/Audio/Earphones", 1499.0, 80, 1),

        # 18. USB-C Multiport Hub (Electronics/Accessories)
        ("P018", "Anker 7-in-1 USB-C Hub Adapter",
         "Lightweight portable dongle with 4K HDMI, 100W Power Delivery, SD Card reader for ultrabooks.",
         "Electronics/Accessories/Hubs", 3499.0, 45, 1),

        # 19. Ergonomic Office Chair (Office/Furniture)
        ("P019", "Green Soul Ergonomic High-Back Mesh Chair",
         "Adjustable lumbar support and 3D armrests for long hours of programming and office productivity.",
         "Office/Furniture/Chairs", 12499.0, 10, 1),

        # 20. Smart Desk LED Light (Home/Lighting)
        ("P020", "Mi Smart LED Desk Lamp 1S",
         "Adjustable color temperature, eye-caring reading light with smartphone app control.",
         "Home/Lighting/Lamps", 2499.0, 35, 1),
    ]

    products = []
    for pid, title, desc, cat, price, stock, ver in raw_specs:
        text = f"{title} {desc}"
        emb = generate_text_embedding(text)
        p = Product(
            id=pid,
            title=title,
            description=desc,
            category_path=cat,
            price=price,
            stock=stock,
            version=ver,
            embedding=emb
        )
        p.compute_fingerprint(64)
        products.append(p)

    return products


def generate_1000_catalogue() -> List[Product]:
    """
    Generate 1000 deterministic products scaling the 20 hand-trace catalogue.
    Uses seeded pseudo-random generation to ensure 100% reproducibility.
    """
    rng = random.Random(42)
    categories = [
        ("Electronics/Computers/Laptops", [
            ("ThinkBook", "Lightweight business laptop with AMD Ryzen, 16GB RAM for Python programming and development.", 52000.0, 59000.0),
            ("Swift Ultra", "Slim 1.1kg featherlight laptop with high-speed SSD for developers and coders.", 51000.0, 59999.0),
            ("VivoBook Slim", "Compact lightweight laptop with crisp OLED screen for software engineers.", 46000.0, 58000.0),
            ("MacBook Pro", "Premium developer workstation with high core counts and ultra-fast unified memory.", 120000.0, 199000.0),
            ("Predator Titan", "Heavy gaming powerhouse laptop with RTX 4080, bulky power brick and high refresh rate.", 85000.0, 160000.0),
            ("Chromebook Flex", "Ultra-budget basic cloud laptop for browsing and elementary school programming.", 19999.0, 29999.0),
            ("Latitude Rugged", "Durable enterprise laptop with spill-resistant keyboard and corporate security.", 62000.0, 89000.0),
            ("Inspiron Slim", "Everyday portable laptop with anti-glare screen for home and coding tasks.", 43000.0, 57000.0),
        ]),
        ("Electronics/Accessories/Keyboards", [
            ("Mechanical Pro 84", "Compact 75% mechanical keyboard with tactile switches for fast typing.", 3500.0, 8999.0),
            ("Silent Membrane Board", "Quiet slim keyboard with multimedia hotkeys for quiet office environments.", 999.0, 2499.0),
            ("Ergo Split Keyboard", "Split ergonomic ortholinear layout reducing wrist strain during long programming.", 11000.0, 18500.0),
        ]),
        ("Electronics/Accessories/Mice", [
            ("Precision Wireless Mouse", "High DPI optical sensor with magnetic scroll wheel for developer efficiency.", 1499.0, 7999.0),
            ("Ergonomic Vertical Mouse", "Handshake grip posture mouse preventing carpal tunnel during coding.", 2200.0, 5400.0),
        ]),
        ("Electronics/Displays/Monitors", [
            ("27-inch 4K IPS Monitor", "Ultra-sharp programming display with 99% sRGB and pivot rotation.", 24000.0, 48000.0),
            ("34-inch Ultrawide Curved Screen", "Panoramic screen space for side-by-side terminal, editor and browser windows.", 38000.0, 72000.0),
        ]),
        ("Electronics/Audio/Headphones", [
            ("Studio Monitor Pro Headphones", "Over-ear closed-back headphones with flat frequency response for focus.", 4500.0, 16999.0),
            ("Active Noise Cancelling Wireless", "Bluetooth headset with active noise cancellation for open-plan offices.", 6999.0, 28999.0),
        ]),
        ("Books/Education/ComputerScience", [
            ("Data Structures & Algorithms in C++", "In-depth treatment of cache-aware algorithm engineering and trees.", 650.0, 1400.0),
            ("Modern Distributed Systems Guide", "Comprehensive patterns for sharding, replication and stream processing.", 799.0, 1699.0),
        ]),
        ("Office/Furniture/Chairs", [
            ("High-Back Mesh Ergonomic Chair", "Breathable mesh chair with 3D lumbar support for programmers.", 8500.0, 22000.0),
        ]),
        ("Home/Lighting/Lamps", [
            ("Smart Monitor Light Bar", "Screen-mounted desk lamp eliminating glare for nighttime coding.", 2100.0, 4999.0),
        ]),
    ]

    products = list(get_20_hand_trace_products())
    target_count = 1000
    current_id_num = 21

    while len(products) < target_count:
        cat_path, templates = rng.choice(categories)
        model_name, desc_template, min_p, max_p = rng.choice(templates)
        spec_var = rng.randint(100, 999)
        title = f"{model_name} Model-{spec_var}"
        desc = f"{desc_template} Featuring variant spec #{spec_var} with enhanced reliability."

        # Add intentional duplicates or variations periodically
        if rng.random() < 0.05 and len(products) > 25:
            # Duplicate another product with slight variation
            source_p = rng.choice(products)
            title = f"{source_p.title} - Re-import"
            desc = source_p.description
            price = source_p.price
            stock = rng.randint(1, 20)
        else:
            price = round(rng.uniform(min_p, max_p), -1)
            # 10% chance of being out of stock
            stock = 0 if rng.random() < 0.10 else rng.randint(1, 80)

        pid = f"P{current_id_num:04d}"
        emb = generate_text_embedding(f"{title} {desc}")
        p = Product(
            id=pid,
            title=title,
            description=desc,
            category_path=cat_path,
            price=price,
            stock=stock,
            version=1,
            embedding=emb
        )
        p.compute_fingerprint(64)
        products.append(p)
        current_id_num += 1

    return products


def generate_seeded_events(products: List[Product], count: int = 5000) -> List[Event]:
    """
    Generate deterministic sequence of search, view, and purchase events
    with timestamps and anonymous user IDs.
    """
    rng = random.Random(1337)
    sample_queries = [
        "lightweight laptop for programming",
        "coding laptop under 60000",
        "mechanical keyboard gateron",
        "ergonomic mouse for software engineers",
        "4k monitor for dual screen",
        "noise cancelling headphones for developer",
        "python algorithms book",
        "usb-c hub adapter",
        "student laptop budget",
        "portable developer machine"
    ]
    num_users = 350
    user_ids = [f"usr_{i:04d}" for i in range(1, num_users + 1)]
    base_time = 1774000000.0  # Simulated epoch
    events = []

    for i in range(count):
        etype = rng.choices(["search", "view", "purchase"], weights=[0.55, 0.35, 0.10])[0]
        uid = rng.choice(user_ids)
        base_time += rng.uniform(0.1, 2.5)  # events spaced by 0.1s to 2.5s
        ev_id = f"EVT_{i+1:06d}"

        if etype == "search":
            q = rng.choice(sample_queries)
            ev = Event(
                event_id=ev_id,
                event_type="search",
                user_id=uid,
                query=q,
                timestamp=base_time,
                metadata={"max_price": 60000 if "60000" in q else None}
            )
        elif etype == "view":
            target_p = rng.choice(products)
            ev = Event(
                event_id=ev_id,
                event_type="view",
                user_id=uid,
                product_id=target_p.id,
                timestamp=base_time,
                metadata={"category": target_p.category_path, "price": target_p.price}
            )
        else: # purchase
            target_p = rng.choice(products)
            ev = Event(
                event_id=ev_id,
                event_type="purchase",
                user_id=uid,
                product_id=target_p.id,
                timestamp=base_time,
                metadata={"amount": target_p.price, "units": 1}
            )
        events.append(ev)

    return events

