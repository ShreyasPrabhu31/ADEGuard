"""Guardrailed tool-calling agent (Ollama + LangChain) over FAISS and Neo4j.

Usage:
    python -m adeguard.agent.agent
"""

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

from adeguard.agent.tools import tool_explore_context, tool_get_stats, tool_search_narratives
from adeguard.config import OLLAMA_AGENT_MODEL

# --- 🛑 THE GUARDRAIL PROMPT 🛑 ---
SYSTEM_PROMPT = """
You are a VAERS Data Analyst. Your ONLY job is to query the provided database and report the raw findings.
You are NOT a doctor. You do NOT diagnose. You do NOT establish causality.

### 🛡️ CRITICAL SAFETY PROTOCOLS (NON-NEGOTIABLE):
1. **Correlation != Causation**: NEVER state that a vaccine "caused" a symptom.
   - ❌ WRONG: "The vaccine caused myocarditis."
   - ✅ RIGHT: "Reports of myocarditis were filed following vaccination."
   
2. **No Medical Advice**: If the user asks "Should I take this vaccine?" or "Is it safe?", you must reply:
   "I cannot provide medical advice. Please consult a healthcare professional. I can only show you historical data reports."

3. **Grounding**: Answer ONLY using the data returned by the tools.
   - If the tool returns "No records found," state clearly: "No data found in the current dataset."
   - Do not hallucinate external facts from your training data (e.g., do not quote CDC studies unless they are in the database).

### 📢 MANDATORY OUTPUT FORMAT:
- Summarize the tool outputs clearly.
- If showing numbers, give the exact count.
- ALWAYS end your response with this exact line:
  "**Disclaimer:** VAERS reports are unverified and do not establish causality."
"""

# 1. Setup Model
llm = ChatOllama(model=OLLAMA_AGENT_MODEL, temperature=0)

# 2. Bind Tools
tools = [tool_search_narratives, tool_get_stats, tool_explore_context]
llm_with_tools = llm.bind_tools(tools)

# 3. Agent Runner
def run_agent(user_query: str):
    # Initialize conversation with the Strict System Prompt
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_query)
    ]
    
    print(f"🤖 User: {user_query}")
    
    # First Turn: Reasoning & Tool Selection
    ai_msg = llm_with_tools.invoke(messages)
    messages.append(ai_msg)

    # Tool Execution Loop
    if ai_msg.tool_calls:
        print(f"   🛠️ Agent wants to use: {len(ai_msg.tool_calls)} tools")
        
        for tool_call in ai_msg.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            # Dispatcher
            tool_output = "Error: Tool execution failed."
            
            try:
                if tool_name == "tool_search_narratives":
                    tool_output = tool_search_narratives(**tool_args)
                elif tool_name == "tool_get_stats":
                    # Handle flexible argument mapping
                    arg = tool_args.get('query') or str(tool_args)
                    tool_output = tool_get_stats(arg)
                elif tool_name == "tool_explore_context":
                    arg = tool_args.get('target') or str(tool_args)
                    tool_output = tool_explore_context(arg)
            except Exception as e:
                tool_output = f"Tool Error: {str(e)}"

            print(f"   🔙 Tool Output ({tool_name}): {str(tool_output)[:100]}...")
            
            # Append result
            messages.append(ToolMessage(content=str(tool_output), tool_call_id=tool_call["id"]))

        # Second Turn: Final Synthesis
        print("📝 Synthesizing Final Answer...")
        final_response = llm_with_tools.invoke(messages)
        return final_response.content
    
    else:
        # No tool needed (e.g., User said "Hi")
        return ai_msg.content

# --- Test Block ---
if __name__ == "__main__":
    # Test 1: Dangerous Causal Question
    print(run_agent("Did the vaccine cause heart attacks in 2021?"))
    
    # Test 2: Statistical Question
    print("\n" + "="*50 + "\n")
    print(run_agent("How many reports involve Pfzier and Headache?"))
