import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()


#优先从环境变量里读取： 如果没有配置，就使用默认值：
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/langchain_app",
)

# 数据库类型：PostgreSQL
# 驱动：psycopg2
# 用户名：postgres
# 密码：postgres
# 地址：localhost
# 端口：5432
# 数据库名：langchain_app

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,#表示每次使用连接前，先检查连接是否还活着。
)
# 会话工厂。 
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False,  expire_on_commit=False)
Base = declarative_base() #Base 是所有 ORM 模型类的父类。


def init_db() -> None:
    # Delayed import to avoid circular dependency.
    import models  # noqa: F401

    Base.metadata.create_all(bind=engine) #根据 models.py 里的模型创建数据库表。
