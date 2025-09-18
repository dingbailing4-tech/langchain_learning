import os
#引入langchain聊天场景的提示词模板
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatResult, ChatGeneration
from typing import List, Optional
import dashscope
from dashscope import Generation
class ChatQwen(BaseChatModel):
    model_name: str = "qwen_max"
    temperature: float = 0.7
    api_key: Optional[str] = None

    @property
    def _llm_type(self) -> str:
        return "qwen"
    def _format_message(self, message):
        """将 LangChain 消息转换为 Qwen 支持的 role"""
        if isinstance(message, HumanMessage):
            return {"role": "user", "content": message.content}
        elif isinstance(message, AIMessage):
            return {"role": "assistant", "content": message.content}
        elif isinstance(message, SystemMessage):
            return {"role": "system", "content": message.content}
        else:
            # 兜底：尝试识别 .type
            role_map = {
                "human": "user",
                "ai": "assistant",
                "system": "system"
            }
            role = role_map.get(message.type, message.type)
            if role not in ["user", "assistant", "system", "function", "plugin", "tool"]:
                raise ValueError(f"Invalid role: {role}")
            return {"role": role, "content": message.content}
    def _generate(self,messages: List[BaseMessage], **kwargs) -> ChatResult:
        if self.api_key:
            dashscope.api_key = self.api_key
        
        msg_list = [self._format_message(msg) for msg in messages]
        
        response = Generation.call(
            model = self.model_name,
            messages = msg_list,
            temperature = self.temperature
        )
        if response.status_code == 200:
            content = response.output.text
            usage = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.total_tokens
            }
            
            generation = ChatGeneration(
                message=AIMessage(content=content, usage_metadata=usage)  # ✅ 添加 usage
            )
            return ChatResult(generations=[generation], llm_output=usage)  # ✅ 可选：返回 llm_output
        else:
            raise Exception(f"Qwen API Error: {response.code}, {response.message}")

