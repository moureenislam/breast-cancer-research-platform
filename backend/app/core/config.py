from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_database: str = "breast_cancer"
    mysql_user: str = ""
    mysql_password: str = ""
    database_url: str | None = None
    secret_key: str = ""
    jwt_expire_minutes: int = 60
    upload_directory: str = "./var/uploads"
    report_directory: str = "./var/reports"
    max_upload_size: int = 10 * 1024 * 1024
    model_path: str = ""
    ollama_url: str = "http://127.0.0.1:11434"  # local language model for the question box
    assistant_model: str = "breast-ai-assistant"  # fine-tuned in this project, see ml/llm
    assistant_fallback: str = "gemma3:4b"  # used if the first model is not installed
    assistant_timeout: int = 60
    frontend_origins: str = "http://127.0.0.1:5173,http://localhost:5173"

    @property
    def sqlalchemy_url(self) -> URL | str:
        if self.database_url:
            return self.database_url
        return URL.create("mysql+pymysql", username=self.mysql_user, password=self.mysql_password, host=self.mysql_host, port=self.mysql_port, database=self.mysql_database)

settings = Settings()
