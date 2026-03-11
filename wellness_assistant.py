"""
AI Wellness Assistant - Virtual Hospital Receptionist
A LangGraph-based agent for early health awareness and screening
"""

from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import json
from datetime import datetime


class AssistantState(TypedDict):
    """State management for the wellness assistant conversation"""
    messages: Annotated[list, add_messages]
    user_intent: str  # "mental_health", "symptoms", "wellness"
    ward_classification: str  # "general", "emergency", "mental_health"
    collected_data: dict  # User information collected step-by-step
    current_question: str  # Current question being asked
    conversation_stage: str  # "greeting", "intent_detection", "data_collection", "classification", "guidance"
    risk_level: str  # "low", "medium", "high"
    requires_clarification: bool
    final_guidance: str


class WellnessAssistant:
    """
    AI Wellness Assistant Agent using LangGraph
    Functions as a virtual hospital receptionist for early health screening
    """
    
    def __init__(self, api_provider: str = "openai", api_key: str = None):
        """
        Initialize the Wellness Assistant
        
        Args:
            api_provider: "openai" or "google" (Gemini)
            api_key: API key for the chosen provider
        """
        self.api_provider = api_provider.lower()
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        
        # Initialize LLM based on provider
        if self.api_provider == "openai":
            self.llm = ChatOpenAI(
                model="gpt-4",
                temperature=0.7,
                api_key=self.api_key
            )
        elif self.api_provider == "google":
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-pro",
                temperature=0.7,
                google_api_key=self.api_key
            )
        else:
            raise ValueError("api_provider must be 'openai' or 'google'")
        
        # Build the agent graph
        self.workflow = self._build_workflow()
        self.app = self.workflow.compile()
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow for the wellness assistant"""
        workflow = StateGraph(AssistantState)
        
        # Define nodes
        workflow.add_node("start", self._start_node)
        workflow.add_node("router", self._router_node)
        workflow.add_node("collect_data", self._collect_data_node)
        workflow.add_node("classify_ward", self._classify_ward_node)
        workflow.add_node("validate", self._validate_node)
        workflow.add_node("generate_response", self._generate_response_node)
        
        # Define edges
        workflow.set_entry_point("start")
        workflow.add_edge("start", "router")
        workflow.add_conditional_edges(
            "router",
            self._route_after_intent,
            {
                "collect_data": "collect_data",
                "classify": "classify_ward"
            }
        )
        workflow.add_edge("collect_data", "classify_ward")
        workflow.add_edge("classify_ward", "validate")
        workflow.add_edge("validate", "generate_response")
        workflow.add_edge("generate_response", END)
        
        return workflow
    
    def _start_node(self, state: AssistantState) -> AssistantState:
        """Initial greeting and setup"""
        if not state.get("messages"):
            greeting = (
                "Hello! I'm your AI Wellness Assistant, here to help with early health awareness. "
                "I'm not a medical professional, but I can help guide you to appropriate care.\n\n"
                "⚠️ **Important Disclaimer**: This assistant provides general wellness guidance only. "
                "It does not provide medical diagnosis, treatment, or prescriptions. "
                "For medical emergencies, please call emergency services immediately.\n\n"
                "How can I help you today? Are you experiencing any symptoms, mental health concerns, "
                "or looking for general wellness guidance?"
            )
            state["messages"] = [AIMessage(content=greeting)]
            state["conversation_stage"] = "greeting"
            state["collected_data"] = {}
            state["requires_clarification"] = False
        
        return state
    
    def _router_node(self, state: AssistantState) -> AssistantState:
        """Detect user intent from their message"""
        messages = state.get("messages", [])
        if not messages:
            return state
        
        # Get the last user message
        last_user_msg = None
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                last_user_msg = msg.content
                break
        
        if not last_user_msg:
            return state
        
        # Use LLM to detect intent
        intent_prompt = f"""Analyze the following user message and classify their intent into one of these categories:
1. "mental_health" - User mentions stress, anxiety, depression, emotional distress, mood issues, mental health concerns
2. "symptoms" - User describes physical symptoms, pain, illness, or health issues
3. "wellness" - User asks about general wellness, prevention, healthy living, or routine health questions

User message: "{last_user_msg}"

Respond with ONLY the category name (mental_health, symptoms, or wellness)."""

        try:
            response = self.llm.invoke([HumanMessage(content=intent_prompt)])
            intent = response.content.strip().lower()
            
            # Validate intent
            if intent not in ["mental_health", "symptoms", "wellness"]:
                # Fallback to symptoms if unclear
                intent = "symptoms"
            
            state["user_intent"] = intent
            state["conversation_stage"] = "intent_detection"
            
        except Exception as e:
            print(f"Error in intent detection: {e}")
            state["user_intent"] = "symptoms"  # Default fallback
        
        return state
    
    def _route_after_intent(self, state: AssistantState) -> str:
        """Route after intent detection"""
        if state.get("requires_clarification"):
            return "collect_data"
        else:
            return "classify"
    
    def _collect_data_node(self, state: AssistantState) -> AssistantState:
        """Collect user information step-by-step (one question at a time)"""
        collected = state.get("collected_data", {})
        intent = state.get("user_intent", "symptoms")
        
        # Determine what information we need based on intent
        required_fields = self._get_required_fields(intent)
        
        # Check what we still need
        missing_fields = [field for field in required_fields if field not in collected]
        
        if missing_fields:
            # Ask for the next missing field
            field = missing_fields[0]
            question = self._generate_question(field, intent, collected)
            state["current_question"] = question
            state["requires_clarification"] = True
            
            # Add AI message with question
            state["messages"].append(AIMessage(content=question))
        else:
            # All data collected
            state["requires_clarification"] = False
        
        return state
    
    def _get_required_fields(self, intent: str) -> list:
        """Get required fields based on intent"""
        if intent == "mental_health":
            return ["duration", "severity", "impact"]
        elif intent == "symptoms":
            return ["symptom_description", "duration", "severity"]
        elif intent == "wellness":
            return ["wellness_topic"]
        return []
    
    def _generate_question(self, field: str, intent: str, collected: dict) -> str:
        """Generate appropriate question for a field"""
        questions = {
            "symptom_description": "Can you describe your symptoms in more detail?",
            "duration": "How long have you been experiencing this? (e.g., hours, days, weeks)",
            "severity": "On a scale of 1-10, how severe would you rate this? (1 = mild, 10 = severe)",
            "impact": "How is this affecting your daily life or activities?",
            "wellness_topic": "What specific aspect of wellness would you like guidance on?"
        }
        
        return questions.get(field, f"Can you tell me more about {field}?")
    
    def _classify_ward_node(self, state: AssistantState) -> AssistantState:
        """Classify user into appropriate ward"""
        intent = state.get("user_intent", "symptoms")
        collected = state.get("collected_data", {})
        messages = state.get("messages", [])
        
        # Extract user information from messages
        user_info = self._extract_user_info(messages, collected)
        
        # Use LLM for ward classification
        classification_prompt = self._build_classification_prompt(intent, user_info)
        
        try:
            response = self.llm.invoke([HumanMessage(content=classification_prompt)])
            result = response.content.strip()
            
            # Parse classification result
            ward, risk_level = self._parse_classification(result)
            
            state["ward_classification"] = ward
            state["risk_level"] = risk_level
            state["conversation_stage"] = "classification"
            
        except Exception as e:
            print(f"Error in ward classification: {e}")
            # Default to general ward
            state["ward_classification"] = "general"
            state["risk_level"] = "low"
        
        return state
    
    def _build_classification_prompt(self, intent: str, user_info: dict) -> str:
        """Build prompt for ward classification"""
        return f"""You are a healthcare triage assistant. Classify the user into one of three wards based on their information:

WARD OPTIONS:
1. "general" - Mild symptoms, routine wellness queries, non-urgent concerns
2. "emergency" - Severe symptoms, urgent health issues, life-threatening situations, severe pain (8+), recent trauma
3. "mental_health" - Stress, anxiety, depression, emotional distress, mental health concerns

USER INTENT: {intent}
USER INFORMATION: {json.dumps(user_info, indent=2)}

ETHICAL CONSTRAINTS:
- Do NOT provide medical diagnosis
- Do NOT prescribe medications
- For severe symptoms (pain 8+, difficulty breathing, chest pain, severe mental health crisis), classify as "emergency"
- For mental health concerns, classify as "mental_health"
- For routine wellness questions, classify as "general"

Respond in this EXACT format:
WARD: [ward_name]
RISK: [low/medium/high]

Example:
WARD: emergency
RISK: high"""

    def _parse_classification(self, result: str) -> tuple:
        """Parse classification result from LLM"""
        ward = "general"
        risk = "low"
        
        lines = result.lower().split("\n")
        for line in lines:
            if "ward:" in line:
                ward_part = line.split("ward:")[-1].strip()
                if "emergency" in ward_part:
                    ward = "emergency"
                elif "mental" in ward_part or "mental_health" in ward_part:
                    ward = "mental_health"
                else:
                    ward = "general"
            elif "risk:" in line:
                risk_part = line.split("risk:")[-1].strip()
                if "high" in risk_part:
                    risk = "high"
                elif "medium" in risk_part:
                    risk = "medium"
                else:
                    risk = "low"
        
        return ward, risk
    
    def _extract_user_info(self, messages: list, collected: dict) -> dict:
        """Extract user information from conversation messages"""
        info = collected.copy()
        
        # Extract from recent user messages
        for msg in messages:
            if isinstance(msg, HumanMessage):
                content = msg.content.lower()
                
                # Extract duration mentions
                if any(word in content for word in ["hour", "day", "week", "month"]):
                    if "duration" not in info:
                        info["duration"] = content
                
                # Extract severity mentions
                if any(word in content for word in ["sever", "pain", "scale", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]):
                    if "severity" not in info:
                        info["severity"] = content
        
        return info
    
    def _validate_node(self, state: AssistantState) -> AssistantState:
        """Validate collected data and ensure ethical constraints"""
        ward = state.get("ward_classification", "general")
        risk = state.get("risk_level", "low")
        
        # Ensure emergency cases are flagged
        if ward == "emergency" and risk != "high":
            state["risk_level"] = "high"
        
        # Ensure ethical disclaimer is always present
        state["conversation_stage"] = "validation"
        
        return state
    
    def _generate_response_node(self, state: AssistantState) -> AssistantState:
        """Generate final AI response with guidance"""
        ward = state.get("ward_classification", "general")
        risk = state.get("risk_level", "low")
        intent = state.get("user_intent", "symptoms")
        messages = state.get("messages", [])
        
        # Build guidance prompt
        guidance_prompt = self._build_guidance_prompt(ward, risk, intent, messages)
        
        try:
            response = self.llm.invoke([HumanMessage(content=guidance_prompt)])
            guidance = response.content.strip()
            
            # Add ethical disclaimer
            disclaimer = (
                "\n\n⚠️ **IMPORTANT DISCLAIMER**: "
                "This guidance is for informational purposes only and does not constitute medical advice, "
                "diagnosis, or treatment. Please consult with a qualified healthcare professional for "
                "proper medical evaluation. If you are experiencing a medical emergency, call emergency "
                "services immediately."
            )
            
            if ward == "emergency":
                emergency_notice = (
                    "\n\n🚨 **URGENT**: Based on your symptoms, this may require immediate medical attention. "
                    "Please seek emergency care or call emergency services right away."
                )
                guidance = emergency_notice + guidance + disclaimer
            else:
                guidance = guidance + disclaimer
            
            state["final_guidance"] = guidance
            state["messages"].append(AIMessage(content=guidance))
            state["conversation_stage"] = "guidance"
            
        except Exception as e:
            print(f"Error generating guidance: {e}")
            state["final_guidance"] = (
                "Thank you for sharing your concerns. I recommend consulting with a healthcare professional "
                "for proper evaluation and guidance."
            )
            state["messages"].append(AIMessage(content=state["final_guidance"]))
        
        return state
    
    def _build_guidance_prompt(self, ward: str, risk: str, intent: str, messages: list) -> str:
        """Build prompt for generating guidance"""
        # Get user's main concern from messages
        user_concern = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                user_concern = msg.content
                break
        
        return f"""You are a compassionate AI Wellness Assistant acting as a virtual hospital receptionist. 
Generate helpful, empathetic guidance for the user based on their ward classification.

WARD: {ward}
RISK LEVEL: {risk}
USER INTENT: {intent}
USER CONCERN: {user_concern}

GUIDELINES:
1. Be empathetic, professional, and supportive
2. Provide general wellness guidance appropriate to their ward
3. Suggest next steps (e.g., "Consider scheduling an appointment with...")
4. For mental health ward: Provide supportive guidance and resources
5. For emergency ward: Strongly recommend immediate medical attention
6. For general ward: Provide routine wellness advice
7. DO NOT provide medical diagnosis or prescriptions
8. Use a warm, hospital-appropriate tone

Generate a helpful response (2-3 paragraphs) that guides the user appropriately."""

    def chat(self, user_input: str, config: dict = None) -> str:
        """
        Main chat interface for the wellness assistant
        
        Args:
            user_input: User's message
            config: Optional configuration for the agent
            
        Returns:
            Assistant's response
        """
        # Initialize or get current state
        if config is None:
            config = {}
        
        # Create initial state if needed
        state = {
            "messages": [HumanMessage(content=user_input)],
            "collected_data": {},
            "conversation_stage": "greeting",
            "requires_clarification": False
        }
        
        # Run the agent
        result = self.app.invoke(state, config)
        
        # Get the last AI message
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                return msg.content
        
        return "I'm here to help. Could you tell me more about your concern?"
    
    def get_patient_summary(self, state: AssistantState) -> dict:
        """Generate structured patient summary for healthcare routing"""
        return {
            "timestamp": datetime.now().isoformat(),
            "ward_classification": state.get("ward_classification", "general"),
            "risk_level": state.get("risk_level", "low"),
            "user_intent": state.get("user_intent", "unknown"),
            "collected_data": state.get("collected_data", {}),
            "recommendation": state.get("final_guidance", "")
        }


# Convenience function for easy usage
def create_assistant(api_provider: str = "openai", api_key: str = None) -> WellnessAssistant:
    """Create a Wellness Assistant instance"""
    return WellnessAssistant(api_provider=api_provider, api_key=api_key)
