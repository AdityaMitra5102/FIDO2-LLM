from base64 import urlsafe_b64decode, urlsafe_b64encode
from fido2.webauthn import AuthenticationResponse, AuthenticatorAssertionResponse, CollectedClientData, AuthenticatorData, AuthenticatorAttachment, PublicKeyCredentialRequestOptions
import json

#AuthenticatorData, CollectedClientData are both bytes
#AuthenticatorAssertionResponse and AuthenticationResponse are JSON

def to_b64(x):
	return urlsafe_b64encode(x).rstrip(b"=").decode()
	
def from_b64(x):
	return urlsafe_b64decode(x+("="* (4-(len(x)%4)%4)))

def serialize_response(resp):
	serialized_authentication_response={
		"id": to_b64(resp.raw_id),
		"response":{
			"client_data": to_b64(bytes(resp.response.client_data)),
			"authenticator_data": to_b64(bytes(resp.response.authenticator_data)),
			"signature": to_b64(bytes(resp.response.signature)),
			"user_handle": to_b64(bytes(resp.response.user_handle)) if resp.response.user_handle else "",
		},
		"authenticator_attachment": resp.authenticator_attachment.value
	}
	return(json.dumps(serialized_authentication_response))
	
def deserialize_response(serialized_str):
	serialized=json.loads(serialized_str)
	resp1=AuthenticatorAssertionResponse(
		client_data=CollectedClientData(from_b64(serialized.get("response").get("client_data"))),
		authenticator_data= AuthenticatorData(from_b64(serialized.get("response").get("authenticator_data"))),
		signature = from_b64(serialized.get("response").get("signature")),
		user_handle = from_b64(serialized.get("response").get("user_handle")) if serialized.get("response").get("user_handle") else None,
	)
	resp2=AuthenticationResponse(
		raw_id=from_b64(serialized.get("id")),
		response=resp1,
		authenticator_attachment= AuthenticatorAttachment(serialized.get("authenticator_attachment"))
	)
	return resp2
	
def serialize_request(req):
	serialized_request={
		"challenge": to_b64(req.challenge),
		"rp_id": req.rp_id
	}
	return json.dumps(serialized_request)
	
def deserialize_request(serialized_str):
	serialized=json.loads(serialized_str)
	req= PublicKeyCredentialRequestOptions(
		challenge=from_b64(serialized.get("challenge")),
		rp_id=serialized.get("rp_id")
	)
	return req
	
	
	
	
	
	
	