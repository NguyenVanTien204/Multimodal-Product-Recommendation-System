"""Rule-based understanding of a shopper's message.

    text.py      fold() / detect_lang(): accent-free lower-case text and the language of a message
    lexicon.py   word tables (Vietnamese product words -> English, colours, filler phrases)
    price.py     "dưới 500k", "from $20 to $50", "rẻ hơn" -> VND bounds
    entities.py  ordinals ("sản phẩm 2"), product nouns, colour, rating, audience
    parser.py    parse_intent(): combines the above into an `Intent` (what to do + which filters)
"""
from .entities import parse_audiences
from .parser import Intent, parse_intent
from .price import PriceSpec, parse_price
from .text import detect_lang, fold

__all__ = ["Intent", "PriceSpec", "detect_lang", "fold", "parse_audiences", "parse_intent", "parse_price"]
