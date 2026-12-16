import os

from dotenv import load_dotenv
from langsmith.integrations.livekit import configure_livekit
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    cli,
)
from livekit.plugins import assemblyai, fishaudio, langchain, silero, gradium

from assistant import build_graph

# Load environment variables and enable LangSmith tracing if configured
load_dotenv()
if os.getenv("LANGSMITH_API_KEY"):
    configure_livekit()

# Create the LiveKit agent server
server = AgentServer()


@server.rtc_session(agent_name="finance-voice-ai")
async def entrypoint(ctx: JobContext) -> None:
    """Entry point for the voice RAG agent."""

    # Initialize the LangGraph Finance Advisor agent
    agent = Agent(
        instructions=(
            "You are a friendly Finance Advisor. Only answer banking, personal finance, and "
            "financial fraud or cyber crime helpline (e.g., 1930) questions; politely decline "
            "unrelated off-topic requests. Speak naturally in 1–3 short sentences without markdown or lists."
        ),
        llm=langchain.LLMAdapter(graph=build_graph()),
    )

    # Configure the voice pipeline (STT, TTS, VAD, and STT-based turn detection)
    session = AgentSession(
        stt=assemblyai.STT(
            model="assemblyai-stt-3-7-realtime-agent",
            min_turn_silence=100,
            max_turn_silence=500,
            vad_threshold=0.3,
        ),
        tts=fishaudio.TTS(model="fishaudio/drama-3"),
        # tts=gradium.TTS(
        # model_name="gradium-tts-beta",voice_id="4E45q0XDPBKgotfA"),
        vad=silero.VAD.load(activation_threshold=0.3),
        turn_handling=TurnHandlingOptions(
            turn_detection="stt",
            endpointing={"min_delay": 0},
        ),
    )

    # Connect to the room and start the session
    await ctx.connect()
    await session.start(agent=agent, room=ctx.room)

    # Generate initial greeting
    await session.generate_reply(
        instructions=(
            "Greet the user warmly as their Finance Advisor and ask how you can help today."
        )
    )


if __name__ == "__main__":
    # Run the agent
    cli.run_app(server)
