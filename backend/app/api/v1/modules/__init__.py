from app.api.v1.modules.auto_best_module import router as auto_best_router
from app.api.v1.modules.base_module import router as base_router
from app.api.v1.modules.small_module import router as small_router
from app.api.v1.modules.tiny_module import router as tiny_router

__all__ = ["tiny_router", "base_router", "small_router", "auto_best_router"]
