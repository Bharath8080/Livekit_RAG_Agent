from dotenv import load_dotenv
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, inference
from livekit.plugins import langchain, silero
from langsmith.integrations.livekit import configure_livekit
from rag import build_graph


load_dotenv()

configure_livekit()
server = AgentServer()


@server.rtc_session(agent_name="pdf-rag-assistant")
async def entrypoint(ctx: JobContext) -> None:
    graph = build_graph()
    agent = Agent(
        instructions=(
            "PDF voice assistant. Cover all relevant search_docs points briefly with "
            "exact PDF wording, or say you don't know."
        ),
        llm=langchain.LLMAdapter(graph=graph),
    )
    session = AgentSession(
        stt=inference.STT(model="deepgram/nova-3-general"),
        tts=inference.TTS(
            model="cartesia/sonic-3.6",
            voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
        ),
        vad=silero.VAD.load(),
    )

    await ctx.connect()
    await session.start(agent=agent, room=ctx.room)
    await session.generate_reply(
        instructions="Greet the user in one short sentence."
    )


if __name__ == "__main__":
    cli.run_app(server)
