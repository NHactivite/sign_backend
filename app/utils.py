from datetime import datetime
from bson import ObjectId


def json_safe(obj):
    if isinstance(obj, ObjectId):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items() if k != "_id"}
    if isinstance(obj, list):
        return [json_safe(x) for x in obj]
    return obj