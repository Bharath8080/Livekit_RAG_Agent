from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    cli,
    inference,
)
from livekit.plugins import langchain, silero, fishaudio , deepgram, assemblyai
# from langsmith.integrations.livekit import configure_livekit

from rag import build_graph

# Load environment variables and enable LangSmith tracing
load_dotenv()
# configure_livekit()

# Create the LiveKit agent server
server = AgentServer()


@server.rtc_session(agent_name="medic-voice-ai")
async def entrypoint(ctx: JobContext) -> None:
    """Entry point for the voice RAG agent."""

    # Initialize the LangGraph RAG agent
    agent = Agent(
        instructions="",
        llm=langchain.LLMAdapter(graph=build_graph()),
    )

    # Configure the voice pipeline (STT, TTS, VAD, and turn detection)
    session = AgentSession(
        stt=assemblyai.STT(
        model="assemblyai-stt-3-7-realtime-agent",
        min_turn_silence=100,
        max_turn_silence=500,
        vad_threshold=0.3,
    ),
        # tts="inworld/inworld-tts-2-flash:Ashley",
        tts = fishaudio.TTS(model="fishaudio/drama-3"),
        vad=silero.VAD.load(),
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector(),
        ),
    )

    # Connect to the room and start the session
    await ctx.connect()
    await session.start(agent=agent, room=ctx.room)

    # Generate initial greeting
    await session.generate_reply(
        instructions="Greet the user warmly and ask how you can help."
    )


if __name__ == "__main__":
    # Run the agent
    cli.run_app(server)
