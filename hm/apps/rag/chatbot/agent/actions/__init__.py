"""One module per thing the assistant can do. Each action is `async def (agent, session, intent, req) -> ChatResponse`."""
from .explain import compare, explain
from .feedback import feedback, forget
from .recommend import recommend
from .search import search
from .similar import similar

# intent.action -> handler. "refine" is a search that edits the previous one; greet/help/reset are answered inline.
ACTIONS = {
    "search": search,
    "refine": search,
    "recommend": recommend,
    "similar": similar,
    "explain": explain,
    "compare": compare,
    "feedback": feedback,
    "forget": forget,
}
