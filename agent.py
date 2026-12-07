from dotenv import load_dotenv
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, inference
from livekit.plugins import langchain, silero
from langsmith.integrations.livekit import configure_livekit
from rag import build_graph


load_dotenv()

configure_livekit()
server = AgentServer()


@server.rtc_session(agent_name="medic-voice-ai")
async def entrypoint(ctx: JobContext) -> None:
    agent = Agent(instructions="", llm=langchain.LLMAdapter(graph=build_graph()))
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
        instructions="Greet the user in short sentence."
    )


if __name__ == "__main__":
    cli.run_app(server)