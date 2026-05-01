import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    APP_NAME: str = os.getenv("APP_NAME", "Hastabani — Assamese Sign Language API")
    APP_ENV: str  = os.getenv("APP_ENV", "development")
    APP_PORT: int = int(os.getenv("APP_PORT", 8000))
    DEBUG: bool   = os.getenv("DEBUG", "false").lower() == "true"

    MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017")
    DB_NAME:   str = os.getenv("DB_NAME",   "hastabani")

    MODEL_PATH:     str = os.getenv("MODEL_PATH",     "model.pt")
    LABEL_MAP_PATH: str = os.getenv("LABEL_MAP_PATH", "label_map.json")

    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")


settings = Settings()