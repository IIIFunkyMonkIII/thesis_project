from project.benchmarking.config import RuntimeConfig
from project.controller.LLM.prompt_design.prompt_designer import PromptDesigner, PromptBuffer, Prompt
from project.controller.LLM.controller import Controller
from pathlib import Path
from project.coordinator.agent_result import AgentResult

class ControllerManager:
    def __init__(
        self,
        name:str,
        prompt_buffer_size:int=10,
        saved_buffer:str|None=None,
        runtime_config: RuntimeConfig | None = None,
    ) -> None:
        self.name = name
        self.runtime_config = runtime_config if runtime_config is not None else RuntimeConfig()

        self.designer = PromptDesigner(self.runtime_config.prompt_designer_llm)
        self.buffer = PromptBuffer(buffer_size=prompt_buffer_size)

        default_prompt = (Path(__file__).resolve().parent / "system_prompt.txt").read_text()

        if saved_buffer:
            self.buffer.load(saved_buffer)

        best_prompt = self.buffer.get_best_prompt()

        self.prompt = best_prompt or Prompt(default_prompt)

        self.controller = Controller(
            self.prompt.prompt,
            llm_config=self.runtime_config.controller_llm,
        )

    def update_prompt(self):
        if self.prompt.is_tested:
            self.buffer.add(self.prompt)
        self.prompt = Prompt(self.designer.create_new_prompt(self.buffer))
        self.controller.set_prompt(self.prompt.prompt)

    def add_result(self, result: AgentResult):
        self.prompt.add_result(result)

    def save(self, path):
        if self.prompt.is_tested:
            self.buffer.add(self.prompt)
        self.buffer.save(path)
    
    def load_buffer(self, path):
        if path:
            self.buffer.load(path)
        else:
            print("Failed to load buffer")

    


        
#Make sure the controller manager get the sim results it needs to function
