class SelfHealing:

    def validate(self, answer):

        if answer is None:
            return "I couldn't find this information in the uploaded document."

        if len(answer.strip()) == 0:
            return "I couldn't find this information in the uploaded document."

        return answer