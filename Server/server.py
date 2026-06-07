# Copyright (c) 2018 Yubico AB
# All rights reserved.
#
#   Redistribution and use in source and binary forms, with or
#   without modification, are permitted provided that the following
#   conditions are met:
#
#    1. Redistributions of source code must retain the above copyright
#       notice, this list of conditions and the following disclaimer.
#    2. Redistributions in binary form must reproduce the above
#       copyright notice, this list of conditions and the following
#       disclaimer in the documentation and/or other materials provided
#       with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""
Example demo server to use a supported web browser to call the WebAuthn APIs
to register and use a credential.

See the file README.adoc in this directory for details.

Navigate to http://localhost:5000 in a supported web browser.
"""

import os
import serialize

from flask import Flask, abort, jsonify, redirect, request, session

from fido2.server import Fido2Server
from fido2.webauthn import PublicKeyCredentialRpEntity, PublicKeyCredentialUserEntity, AuthenticationResponse
import pickle
from LLMEncoder import *
from serialize_bytes import *
app = Flask(__name__, static_url_path="")
app.secret_key = os.urandom(32)  # Used for session.

rp = PublicKeyCredentialRpEntity(name="Demo server", id="localhost")
server = Fido2Server(rp)


# Registered credentials are stored globally, in memory only. Single user
# support, state is lost when the server terminates.
credentials = {}

filename='creds.pkl'

def save_creds():
	global credentials
	with open(filename, 'wb') as fl:
		pickle.dump(credentials, fl)
		
def read_creds():
	global credentials
	try:
		with open(filename, 'rb') as fl:
			credentials=pickle.load(fl)
	except Exception as e:
		print(e)
		credentials={}
	
read_creds()
print(credentials)

@app.route("/")
def index():
    return redirect("/index.html")


@app.route("/api/register/begin", methods=["POST"])
def register_begin():
    read_creds()
    user_id=request.args.get("userid", "Dummy")
    options, state = server.register_begin(
        PublicKeyCredentialUserEntity(
            id=user_id.encode(),
            name=user_id,
            display_name=user_id,
        ),
        credentials.get('user_id', []),
        resident_key_requirement="required",
    )

    session["state"] = state
    session["user_id"] = user_id
    print("\n\n\n\n")
    print(dict(options))
    print("\n\n\n\n")

    return jsonify(dict(options))


@app.route("/api/register/complete", methods=["POST"])
def register_complete():
    read_creds()
    response = request.json
    print("RegistrationResponse:", response)
    auth_data = server.register_complete(session["state"], response)
    user_id=session["user_id"]
    if user_id not in credentials:
        credentials[user_id]=[]
    credentials[user_id].append(auth_data.credential_data)
    save_creds()
    print("REGISTERED CREDENTIAL:", auth_data.credential_data)
    return jsonify({"status": "OK"})


@app.route("/api/authenticate/begin", methods=["POST"])
def authenticate_begin():
    read_creds()
    options, state = server.authenticate_begin()
    session["state"] = state

    return jsonify(dict(options))


@app.route("/api/authenticate/complete", methods=["POST"])
def authenticate_complete():
    read_creds()
    response = request.json
    print("AuthenticationResponse:", response)
    user_id=serialize.from_b64(response.get('response').get('userHandle')).decode()
    print("User id ",user_id)
    server.authenticate_complete(
        session.pop("state"),
        credentials[user_id],
        response,
    )
    print("ASSERTION OK")
    return jsonify({"status": "OK", "user": user_id})
    
@app.route("/text/authenticate/begin", methods=["POST"])
def text_authenticate_begin():
	read_creds()
	options, state = server.authenticate_begin()
	session["state"] = state
	ser=serialize_request(options.public_key)
	sertext=hide_full_text(ser)
	return jsonify({'text': sertext})
	
@app.route("/text/authenticate/complete", methods=["POST"])
def text_authenticate_complete():
	read_creds()
	resp=request.json.get('resptext', '')
	state=session['state']
	respbytes=recover_text(resp)
	challenge=state['challenge']
	rp_id=server.rp.id
	authResp=deserialize_response_with_ccd(respbytes, challenge=challenge, rp_id=rp_id)
	
	user_id=authResp.response.user_handle.decode()
	server.authenticate_complete(
		session.pop("state"),
		credentials[user_id],
		authResp
	)
	return jsonify({"status": "OK", "user": user_id})  


def main():
    print(__doc__)
    # Note: using localhost without TLS, as some browsers do
    # not allow Webauthn in case of TLS certificate errors.
    # See https://lists.w3.org/Archives/Public/public-webauthn/2022Nov/0135.html
    app.run(host="localhost", debug=False)


if __name__ == "__main__":
    main()
