"""Word tables of the rule-based NLU. Keys are folded (lower-case, no diacritics); the longest phrase wins.

GLOSSARY / MODIFIERS translate Vietnamese product words to the English the catalog text uses; COLORS maps both
languages to a base colour; FILLERS are request words ("tìm cho tôi", "show me") dropped from the search text."""
from __future__ import annotations

import re

GLOSSARY: dict[str, str] = {
    "ao thun": "t-shirt", "ao phong": "t-shirt", "ao so mi": "dress shirt", "ao khoac": "jacket", "ao len": "sweater",
    "ao hoodie": "hoodie", "ao ni": "hoodie", "ao ba lo": "tank top", "ao vest": "blazer", "ao polo": "polo shirt", "ao dai": "long sleeve top",
    "ao ngưc": "bra", "ao nguc": "bra", "ao": "top shirt", "quan jean": "jeans", "quan bo": "jeans", "quan short": "shorts", "quan dui": "shorts",
    "quan tay": "dress pants", "quan": "pants", "vay": "dress skirt", "dam": "dress", "giay the thao": "sneakers", "giay chay bo": "running shoes",
    "giay cao got": "high heels", "giay luoi": "loafers", "giay tay": "dress shoes", "giay boot": "boots", "giay": "shoes", "dep": "sandals slippers",
    "sandal": "sandals", "bot": "boots", "tui xach": "handbag", "tui deo cheo": "crossbody bag", "tui": "bag", "balo": "backpack", "vi da": "wallet",
    "vi": "wallet", "dong ho": "watch", "nhan": "ring", "day chuyen": "necklace", "vong co": "necklace", "vong tay": "bracelet", "lac tay": "bracelet",
    "bong tai": "earrings", "hoa tai": "earrings", "mu": "hat", "non": "hat", "kinh mat": "sunglasses", "kinh": "glasses", "that lung": "belt",
    "day nit": "belt", "tat": "socks", "vo": "socks", "khan": "scarf", "gang tay": "gloves", "do boi": "swimsuit", "bikini": "bikini",
    "ao croptop": "cropped top", "ao cardigan": "cardigan", "ao bodysuit": "bodysuit", "ao khoac long": "coat", "ao khoac gio": "windbreaker jacket",
    "quan legging": "leggings", "quan au": "trousers", "quan jogger": "joggers", "quan ni": "sweatpants", "quan tat": "tights", "chan vay": "skirt",
    "dam suong": "shift dress", "dam om": "bodycon dress", "jumpsuit": "jumpsuit", "do bo": "set outfit", "bo do": "set outfit", "ao bra": "bralette",
    "quan lot": "briefs underwear", "ao len cardigan": "cardigan", "dep xo ngon": "flip flops", "giay bup be": "flats", "giay de bet": "flats",
    "do lot": "underwear", "do ngu": "pajamas", "kinh ram": "sunglasses", "mu luoi trai": "baseball cap", "khan quang co": "scarf", "khan choang": "scarf", "do the thao": "activewear", "do tap": "workout clothes",
}
MODIFIERS: dict[str, str] = {
    "tre em": "kids", "be gai": "girls", "be trai": "boys", "nam": "men's", "nu": "women's", "cong so": "office work", "di lam": "work office",
    "di tiec": "party", "mua dong": "winter", "mua he": "summer", "qua tang": "gift", "da that": "genuine leather", "da": "leather",
    "chong nuoc": "waterproof", "thoang mat": "breathable", "thoai mai": "comfortable", "em chan": "comfortable cushioned", "sang trong": "elegant luxury",
    "the thao": "sports", "chay bo": "running", "vintage": "vintage", "casual": "casual", "thoi trang": "fashion",
}
COLORS: dict[str, str] = {
    "den": "black", "trang": "white", "do": "red", "xanh duong": "blue", "xanh da troi": "blue", "xanh la": "green", "xanh navy": "navy blue",
    "xanh": "blue", "vang": "yellow", "hong": "pink", "tim": "purple", "cam": "orange", "nau": "brown", "xam": "gray", "kem": "beige",
    "be": "beige", "bac": "silver", "black": "black", "white": "white", "red": "red", "blue": "blue", "green": "green", "yellow": "yellow",
    "pink": "pink", "purple": "purple", "orange": "orange", "brown": "brown", "gray": "gray", "grey": "gray", "beige": "beige",
    "silver": "silver", "gold": "gold", "navy": "navy blue",
}
EN_NOUNS = {
    "shirt", "shirts", "t-shirt", "tee", "jacket", "coat", "sweater", "hoodie", "jeans", "pants", "shorts", "dress", "skirt", "shoes", "shoe",
    "sneakers", "sneaker", "boots", "boot", "sandals", "sandal", "heels", "loafers", "bag", "bags", "handbag", "backpack", "wallet", "watch",
    "watches", "ring", "necklace", "bracelet", "earrings", "hat", "cap", "sunglasses", "belt", "socks", "scarf", "gloves", "swimsuit", "bra",
    "underwear", "pajamas", "blouse", "top", "tops", "leggings", "vest", "suit", "tie", "jewelry", "slippers", "flats", "clothes", "outfit",
}

FILLERS = re.compile(
    r"\b(?:tim|kiem|cho toi|cho minh|giup toi|giup minh|toi muon|minh muon|toi can|minh can|toi dang tim|minh dang tim|muon mua|can mua|xem|hay|giup|"
    r"vui long|ban oi|shop oi|nhe|nha|di|a|show me|find me|i want|i need|i'm looking for|looking for|please|can you|could you|search for|show)\b"
)
