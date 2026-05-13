import typer
from typing import Optional, List
from phi.assistant import Assistant
from phi.storage.assistant.postgres import PgAssistantStorage
from phi.knowledge.pdf import PDFUrlKnowledgeBase
from phi.vectordb.pgvector import PgVector2


import os
from dotenv import load_dotenv
load_dotenv()


os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
db_url = "postgresql+psycopg://agenticai:agenticai@localhost:5432/agenticai"

knowledge_base = PDFUrlKnowledgeBase(
    urls=[
        "https://drive.google.com/file/d/1q9hlgMILvdUUMPVkOOE0rxXslRaE1BGw/view?usp=sharing"
    ],
    vector_db=PgVector2(
        collection="api_design",
        db_url=db_url
    )
)

knowledge_base.load()

storage = PgAssistantStorage(db_url=db_url, table_name="pdf_assistant")

def pdf_assistant(new:bool = False, user:str = "user"):
    run_id: Optional[str] = None

    if not new:
        existing_run_ids: List[str] = storage.list_runs()
    if len(existing_run_ids) > 0:
        run_id = existing_run_ids[0]

    assistant = Assistant(
        run_id=run_id,
        user_id=user,
        storage=storage,
        knowledge_base=knowledge_base,
        show_tool_calls=True,
        search_knowledge=True,
        read_chat_history=True
    )

    if run_id is None:
        print(f"Started Run : {assistant.run_id}\n")
    else:
        print(f"Continuing Run : {run_id}\n")

    assistant.cli_app(markdown=True)


if __name__ == "__main__":
    typer.run(pdf_assistant)


        