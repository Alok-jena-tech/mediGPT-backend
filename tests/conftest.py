import os

os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-at-least-32-characters-long")
os.environ.setdefault("DATABASE_URL", "postgresql://medigpt:test@localhost:5432/medigpt_test")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/1")
