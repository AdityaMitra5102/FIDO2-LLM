from LLMEncoder import *
from serialize_bytes import *
from exampleutils import get_client



def run_auth(text):
	req_bytes=recover_text(text)
	options=deserialize_request(req_bytes)
	print(options)
	client, info = get_client(origin=options.rp_id)
	results = client.get_assertion(options)
	result = results.get_response(0)
	serialized_result=serialize_response(result, omit_ccd=True)
	hidden_result=hide_full_text(serialized_result)
	return hidden_result
	
def main():
	text=input("Enter text")
	resp=run_auth(text)
	print(resp)
	
main()