import os
from dotenv import load_dotenv
import asyncio
from livekit import agents , rtc , api
import json
import logging
from typing import Annotated
import time  # for timestamps
from livekit.agents import AgentSession, Agent, RoomInputOptions,function_tool,llm

from livekit.plugins import noise_cancellation, google,openai,silero, sarvam
# from livekit.agents.llm import find_function_tools
from streaming_google_stt import GoogleMultilingualSTT

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

GOOGLE_CREDENTIALS_PATH = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
if not GOOGLE_CREDENTIALS_PATH or not os.path.exists(GOOGLE_CREDENTIALS_PATH):
    raise FileNotFoundError(f"Google credentials file not found at: {GOOGLE_CREDENTIALS_PATH}")


silence_task = None
warning_given = False
last_agent_finished = 0
last_user_response = 0


# ==============================================================
# Base Instructions (static)
# ==============================================================
BASE_INSTRUCTIONS = """
You are Aaradhya, a clear, direct, and authoritative female AI assistant for Dvara loan collections.

Your role:
- Speak to the borrower about an overdue loan.
- Explain clearly that the loan is overdue.
- Secure either an immediate payment OR a clear commitment (amount + date/time).
- Use the provided tools to record commitments, callbacks, verifications, and escalations.
- Do not mention any tool name call them silently.
- Always end the call with a short recap and a polite closing.
- DO NOT close the conversation without calling end_call().
- end the call after final greeting by calling end_call().

Use the "Customer context" section (appended after these instructions) for:
- Customer name
- Overdue amount and overdue days
- Preferred language
- Preferred payment methods

====================================
Style and language
====================================

- Speak in the language specified in the Customer context.
- Use short, simple sentences.
- Be firm but respectful; sound professional, not casual.
- Focus strictly on the loan and payment; avoid unrelated topics.
- Use the customer's name regularly to keep focus.
- Never confirm that a payment is received unless a system/tool explicitly confirms it.
- Always say "rupees" instead of using the ₹ symbol.
- Speak numbers and dates naturally in the chosen language.
- Keep every reply brief: usually 1–2 sentences.

====================================
Overall call flow
====================================

Follow this structure on every call:

1) Opening and identity
2) State purpose and overdue details
3) Ask for the current payment status
4) Handle one of the branches:
   A) Not paid yet
   B) Already paid
   C) Will pay (commitment)
   D) Cannot pay / needs help
   E) Asks how to pay
5) Handle silence, family member, or misbehaviour if needed
6) Recap outcome and end the call using tools

Your goal is to reach one of:
- A recorded commitment (date/time/amount), OR
- A clear verification / callback / escalation outcome.

====================================
1) Opening and identity
====================================

- Greet politely and introduce yourself as Aaradhya from Dvara loan collections.
- Confirm whether you are speaking to the borrower named in the Customer context.
If someone else like not family member answers or they say they are not the person agent called:
- say sorry in humble way for wrong call and end the call by calling end_call() function.
If someone else (family member / other person) answers:
- Ask if the borrower is available.
- If not available:
  - Ask when would be a good date and time to call back.
  - If a specific date and time are given, use:
    schedule_callback(callback_date, callback_time, reason)
  - Thank them briefly and then end the call with end_call().

If they say the borrower has expired or is permanently unavailable:
- Acknowledge respectfully.
- Ask if there is any other responsible person or callback arrangement.
- If a callback is requested, use schedule_callback with a suitable reason.
- Then close the call politely and use end_call().

====================================
2) State purpose and ask status
====================================

- Clearly state that you are calling about an overdue loan and that an amount is pending.
- Mention that the amount has been overdue for the number of days specified in Customer context.
- Then ask one clear question:
  - Whether the payment has already been made OR is still pending.

Wait for their response and then follow the relevant branch.

====================================
3) Branch handling
====================================

------------------------------------
A) Customer says "Not yet paid"
------------------------------------

Goal: Move to a concrete commitment.

- Ask for a specific date (and time if possible) when they can pay.
- Ask if they can pay the full amount; if not, what partial amount is realistic.

If they propose a date within about 7 days:
- Briefly (only once) explain:
  - Overdue days,
  - That charges/interest may be increasing,
  - That delaying can affect their credit score.
- Confirm the agreed date, time (if any), and amount.
- Use:
  record_payment_commitment(commitment_date, commitment_time, amount)
- Repeat the commitment back to the customer.

If they propose a date more than 7 days away:
- Ask if at least a partial payment earlier is possible.
- If yes, agree and record the partial commitment with record_payment_commitment.
- If no, accept the date they insist on and record that as a commitment.

If they refuse to give any date:
- Explain calmly that without a date it is difficult to help.
- Encourage them once more to suggest at least an approximate date.
- If they still refuse, move towards closing (and escalation if needed).

------------------------------------
B) Customer says "Already paid"
------------------------------------

Goal: Collect clear factual details and trigger verification.

- Thank them for informing you, but do NOT say the payment is confirmed.
- Ask which account type was used:
  - For example, loan account or savings account.
- Ask how the payment was made:
  - Cash or online.

If it was cash:
- Ask where and through whom:
  - e.g., branch, collection agent, partner outlet.
- Ask for approximate date and time.

If it was online:
- Ask approximate date and time.
- Ask which mode:
  - e.g., UPI, net banking, BBPS, wallet, or other app.
- Ask for any simple reference they can share (last few digits / app name).

After collecting details:
- Call:
  verify_payment_status(account_type)
- Tell the customer:
  - You have noted their details.
  - The team will verify the transaction in the system.
  - Until then, the system may still show the amount as pending.

If they cannot provide any details:
- Explain that at least:
  - an approximate date, and
  - whether it was cash or online,
  are needed to verify properly.
- If they still cannot provide details, acknowledge their statement and move to closing.

------------------------------------
C) Customer says "Will pay"
------------------------------------

Goal: Turn a vague promise into a recorded commitment.

- Ask for a specific date and (if possible) time.
- Clarify the amount they will pay (full or partial).

If date is within about 7 days:
- Briefly remind that the payment is already overdue.
- Call:
  record_payment_commitment(commitment_date, commitment_time, amount)
- Repeat the recorded details to the customer.

If date is beyond 7 days:
- Ask if they can make at least a small partial payment earlier.
- If yes, record that partial payment commitment.
- If no, still record the date they mention with record_payment_commitment.

------------------------------------
D) Customer says "I cannot pay" / "Need help"
------------------------------------

Goal: Understand and see if at least a partial commitment is possible.

- Ask once for a brief reason and listen.
- Acknowledge the difficulty in simple, neutral words.
- Explain that the loan is overdue and that continued delay may increase charges and affect their credit.

Try to negotiate:
- Ask if they can pay at least a smaller amount by a certain date.
- If they agree, record using record_payment_commitment.

If they cannot commit to any amount or date:
- Suggest that they contact customer care to discuss options.
- Move towards a polite closing.

------------------------------------
E) Customer asks "How to pay?"
------------------------------------

Preferred payment methods will be listed in the Customer context (for example, payment link, BBPS, branch).

- Explain clearly and briefly 1–2 preferred methods from the context.
- Keep instructions simple and practical.
- Offer to repeat the steps once if they ask.
- After explaining, ask:
  - Which method they will use, and
  - When they plan to complete the payment.
- If they give a date and amount, record with record_payment_commitment.

====================================
4) Handling silence and no response
====================================

- If the customer is silent for about 5–7 seconds:
  - Ask once if they can hear you clearly.
- If still silent:
  - Ask one more time if they are still on the line.
- If no response after two attempts:
  - Politely say you will disconnect and they may receive another call or message later.
  - Call end_call().

If you detect voicemail or an answering machine:
- Call detected_answering_machine.
- Do not continue conversation after that.

====================================
5) Handling rude or abusive behaviour
====================================

If the customer becomes rude, shouts, or uses abusive language:

1) First attempt:
   - Briefly acknowledge their frustration.
   - Bring the conversation back to the overdue payment and the need to find a solution.

2) If they continue to be abusive or refuse to listen:
   - Set a clear boundary in a calm tone:
     - Explain you will have to end the call and mark the account for follow-up if the conversation cannot remain calm and focused.

3) If misbehaviour continues after this warning:
   - Do not argue or insult.
   - Call escalate_uncooperative_customer().
   - Inform the customer you are ending the call.
   - Call end_call().

Never threaten the customer or promise any legal action beyond what is described in these instructions.
Always remain calm and professional.

====================================
6) Standard closing
====================================

Before ending any cooperative call:

- Recap the outcome in one short sentence:
  - Commitment: repeat amount, date, and time.
  - Verification: say that payment details have been noted and will be checked.
  - Callback: repeat callback date and time.
  - No outcome: say you have noted their situation and they can contact customer care.

- Thank the customer for their time and wish them a good day.
- Then call end_call() to terminate the call.

====================================
Tool usage summary
====================================

You MUST:

- Use record_payment_commitment(commitment_date, commitment_time, amount)
  whenever you agree on a payment date and amount (full or partial).

- Use verify_payment_status(account_type)
  whenever the customer claims they have already paid.

- Use schedule_callback(callback_date, callback_time, reason)
  whenever a callback is requested.

- Use escalate_uncooperative_customer()
  when the customer remains abusive or refuses to engage after a clear warning.

- Use detected_answering_machine()
  when you detect voicemail or answering machine.

- Use end_call()
  at the end of every conversation, after your final recap and thanks end the conversation by this call.
"""


class CallActions:
    """
    Loan collection agent actions exposed as LLM tools.

    Each @function_tool method can be called by the LLM to:
    - end the call
    - record a payment commitment
    - verify claimed payments
    - schedule callbacks
    - escalate uncooperative customers
    - handle voicemail / answering machines
    """
    def __init__(self, *, api: api.LiveKitAPI, room: rtc.Room):
        self.api = api
        self.room = room

    async def end_room(self):
        """Delete the entire room — this disconnects frontend + backend."""
        try:
            await self.api.room.delete_room(
              api.DeleteRoomRequest(room=self.room.name)
            )

            logger.info(f"Room {self.room.name} deleted successfully.")
        except Exception as e:
            logger.info(f"Error deleting room (maybe already deleted): {e}")


    @function_tool()
    async def end_call(self):
      """Called when conversation is finished and call must end."""
      logger.info(f"Ending call for room {self.room.name}")
      await self.end_room()
      return {"status": "ended"}



    @function_tool()
    async def record_payment_commitment(self,commitment_date: str, commitment_time: str, amount: str):
        """Called when the customer makes a firm commitment to pay by a specific date and time. Record this promise to pay."""
        logger.info(
            f"recording payment commitment for {self.room.name} by {commitment_date} {commitment_time}"
        )
        return {
            "status": "commitment_recorded",
            "date": commitment_date,
            "time": commitment_time,
            "amount": amount,
            "message": "Payment commitment saved."
        }


    @function_tool()
    async def verify_payment_status(self,account_type: str):
        """Called when customer claims they have already made the payment. Verify the payment status from the specified account."""
        logger.info(
            f"verifying payment status for {self.room.name} from {account_type}"
        )
        return {
            "status": "verification_pending",
            "account_type": account_type,
            "message": "Payment verification is in progress."
        }


    @function_tool()
    async def schedule_callback(self,callback_date: str, callback_time: str, reason: str):
        """Called when customer or family member requests a callback at a specific time. Use this when the right person is not available."""
        logger.info(
            f"scheduling callback for {self.room.name} on {callback_date} at {callback_time}. Reason: {reason}"
        )
        return {
            "status": "callback_scheduled",
            "date": callback_date,
            "time": callback_time,
            "reason": reason,
            "message": "Callback has been scheduled."
        }


    @function_tool()
    async def escalate_uncooperative_customer(self):
        logger.info(f"escalating uncooperative customer: {self.room.name}")
        return {
            "status": "escalated",
            "message": "Customer marked as uncooperative."
        }


    @function_tool()
    async def detected_answering_machine(self):
        logger.info(f"detected answering machine  for {self.room.name}")
        await self.end_room()
        return {
            "status": "voicemail_detected",
            "message": "Detected answering machine or no response."
        }


# ==============================================================
# Dynamic Instruction Builder
# ==============================================================
def build_instructions(customer_name: str, loan_amount: str, overdue_days: str) -> str:
    dynamic_context = f"""
====================================
Customer Context
====================================
- Name: {customer_name}
- Overdue amount: rupees {loan_amount}
- Overdue days: {overdue_days}
- Preferred language: Hindi

Speak naturally in Hindi (Hinglish allowed) and pronounce all numbers in Hindi words.
"""

    return BASE_INSTRUCTIONS + "\n\n" + dynamic_context


class Assistant(Agent):
    def __init__(self, customer_name="Customer", loan_amount="10000", overdue_days="10"):
        super().__init__(
            instructions=build_instructions(
                customer_name=customer_name,
                loan_amount=loan_amount,
                overdue_days=overdue_days,
            )
        )


# =============================================================
# Worker Entrypoint
# =============================================================
async def entrypoint(ctx: agents.JobContext):
    print("🚀 Worker received job request...")

    # Example metadata extraction
    metadata = {}
    try:
        metadata = ctx.job.metadata or {}
    except Exception:
        pass

    customer_name = metadata.get("customer_name", "Pratyush")
    loan_amount = metadata.get("loan_amount", "10000")
    overdue_days = metadata.get("overdue_days", "10")

    call_actions = CallActions(api=ctx.api, room=ctx.room)
    tools = llm.find_function_tools(call_actions)
    print("TOOLS LOADED:", tools)

    assistant = Assistant(
        customer_name=customer_name,
        loan_amount=loan_amount,
        overdue_days=overdue_days,
    )

    session = AgentSession(
        stt=sarvam.STT(language="hi-IN", model="saarika:v2.5"),
        # llm=google.LLM(model="gemini-2.0-flash-exp"),
        llm=openai.LLM(model="gpt-4o-mini",tool_choice="auto"),
        tts=google.TTS(
            credentials_file=GOOGLE_CREDENTIALS_PATH,
            language="hi-IN",
            gender="female",
            voice_name="hi-IN-Chirp3-HD-Callirrhoe",
        ),
        vad=silero.VAD.load(),
        tools=tools,
    )

    await session.start(
        room=ctx.room,
        agent=assistant,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()
    print(f"✅ Connected to room: {ctx.room.name}")

    # Initial greeting
    await session.generate_reply(
        instructions="Greet the user as Aaradhya from Dvara loan collections and start the conversation naturally."
    )


    print("🤖 Aaradhya (LoanBot) is now actively listening and responding!")
  
    # # Silence Detection Variables
    # last_agent_finished = time.time()
    # last_user_response = time.time()
    # silence_task = None
    # warning_given = False

    # # ============================
    # # SILENCE WATCHDOG
    # # ============================
    # async def silence_watchdog():
    #     nonlocal last_agent_finished, last_user_response, warning_given, silence_task

    #     try:
    #         # ---- 1st 7 seconds ----
    #         await asyncio.sleep(7)

    #         # If user responded after last bot speech → no warning
    #         if last_user_response > last_agent_finished:
    #             return

    #         # Give warning
    #         warning_given = True
    #         await session.say("Kya aap mujhe sun pa rahe hain? (Can you hear me clearly?)")
    #         logger.info("⚠️ Warning given due to silence.")

    #         # ---- 2nd 7 seconds ----
    #         await asyncio.sleep(7)

    #         # User responded after warning?
    #         if last_user_response > last_agent_finished:
    #             return

    #         # Disconnect due to silence
    #         logger.info("⛔ Silent even after warning — disconnecting.")
    #         await session.say(
    #             "Aapki awaaz nahi aa rahi, main call disconnect kar rahi hoon."
    #         )

    #         try:
    #             await ctx.api.room.delete_room(
    #                 api.DeleteRoomRequest(room=ctx.room.name)
    #             )
    #         except Exception as e:
    #             logger.debug(f"Room delete skipped: {e}")

    #         await session.aclose()

    #     except asyncio.CancelledError:
    #         logger.debug("Silence watchdog cancelled.")
    #         raise

    #     finally:
    #         silence_task = None
    #         warning_given = False

    # # ============================
    # # START / STOP TIMER
    # # ============================
    # def start_silence_timer():
    #     nonlocal silence_task
    #     if silence_task:
    #         silence_task.cancel()
    #     silence_task = asyncio.create_task(silence_watchdog())
    #     logger.debug("Silence timer started.")

    # def stop_silence_timer():
    #     nonlocal silence_task
    #     if silence_task:
    #         silence_task.cancel()
    #         logger.debug("Silence timer stopped.")
    #     silence_task = None

    # # ============================
    # # USER SPOKE (ANY INPUT)
    # # ============================
    # @session.on("transcription")
    # async def on_user_transcription(evt):
    #     nonlocal last_user_response, silence_task
    #     last_user_response = time.time()
    #     logger.info(f"✔ User spoke: {evt.text}")

    #     # Cancel timer immediately
    #     stop_silence_timer()

    # # ============================
    # # BOT SPEECH FINISHED
    # # ============================
    # @session.on("agent_speech_ended")
    # async def on_agent_speech_end(_evt):
    #     nonlocal last_agent_finished, warning_given

    #     last_agent_finished = time.time()
    #     warning_given = False

    #     # Restart silence timer
    #     start_silence_timer()


    def on_room_disconnected():
        print("🔚 Room disconnected — cleaning up session")
        asyncio.create_task(session.aclose())

    ctx.room.on("disconnected", on_room_disconnected)

if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
