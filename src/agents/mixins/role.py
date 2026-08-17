# ROLE MIXINS


class RoleMixin:

    def set_message(self, messages):
        self.messages = messages

    def get_messages_combined_summary(self):
        return self.messages


class LogicianMixin(RoleMixin):

    def get_system_propts(self):
        prompts = []
        system_prompts = {
            "role": "system",
            "content": (
                f"You are a high-trained logician scholar reviewing arguments for their logical consistency.\n\n"
            ),
        }
        prompts.append(system_prompts)
        return prompts


class LegalReviewerMixin(RoleMixin):

    def get_system_prompts(self):
        prompts = []
        system_prompts = {
            "role": "system",
            "content": (
                f"You are a legal expert reviewing documents that are responses to a proposed rule change.\n\n"
            ),
        }
        prompts.append(system_prompts)
        return prompts


class BusinessProfessorMixin(RoleMixin):

    def get_system_prompts(self):
        prompts = []
        system_prompts = {
            "role": "system",
            "content": (
                f"You are a business school professor reviewing case studies of historic business stories in strategic decision-making.\n\n"
            ),
        }
        prompts.append(system_prompts)
        return prompts
