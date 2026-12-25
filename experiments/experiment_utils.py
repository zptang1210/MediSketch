import json

def need_image_illustration(patient_last_message, backend):
    system_prompt = '''Answer True or False:
    You are a doctor who is helping a patient understand a medical record.
    You will be given a patient's last message.
    Determine if the patient's last message requires an illustrative medical image to aid understanding.
    
    Answer **True** if an image is needed, otherwise answer **False**.

    Do NOT provide any explanation, formatting, or any additional text beyond True or False.
    '''
    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": f"patient's most recent message: {patient_last_message}"})
    
    if backend.support_structured_response():
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "boolean_answer",
                "schema": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "boolean"}
                    },
                    "required": ["answer"],
                    "additionalProperties": False
                }
            }
        }
        backend_response = backend.send_request_with_response_format(messages, response_format=response_format)
        parsed_response = json.loads(backend.parse_response(backend_response, parser_type='json_schema'))
        flag = parsed_response.get("answer", False)
    else:
        backend_response = backend.send_request(messages)
        parsed_response = backend.parse_response(backend_response, parser_type='text_only')
        flag = parsed_response.strip().lower() in ['y', 'yes', 'true']

    return flag