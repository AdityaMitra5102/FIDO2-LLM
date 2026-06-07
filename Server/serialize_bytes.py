from fido2.webauthn import AuthenticationResponse, AuthenticatorAssertionResponse, CollectedClientData, AuthenticatorData, AuthenticatorAttachment, PublicKeyCredentialRequestOptions
import json
import struct
import hashlib

def serialize_response(resp, omit_ccd=False):
    id_bytes = bytes(resp.raw_id)
    client_data_bytes = b"" if omit_ccd else bytes(resp.response.client_data)
    auth_data_bytes = bytes(resp.response.authenticator_data)
    signature_bytes = bytes(resp.response.signature)
    user_handle_bytes = bytes(resp.response.user_handle) if resp.response.user_handle else b""
    attachment_bytes = b"" if omit_ccd else resp.authenticator_attachment.value.encode()
    auth_data_bytes= auth_data_bytes[32:] if omit_ccd else auth_data_bytes


    header = struct.pack(">BHHBBB", len(id_bytes), len(client_data_bytes), len(auth_data_bytes), len(signature_bytes), len(user_handle_bytes), len(attachment_bytes)) if not omit_ccd else struct.pack(">BHBB", len(id_bytes), len(auth_data_bytes), len(signature_bytes), len(user_handle_bytes))    

    return header + id_bytes + client_data_bytes + auth_data_bytes + signature_bytes + user_handle_bytes + attachment_bytes


def deserialize_response_with_ccd(data: bytes, challenge: bytes, rp_id: str):
    header_size = struct.calcsize(">BHBB")
    id_len, ad_len, sig_len, uh_len = struct.unpack(">BHBB", data[:header_size])

    offset = header_size
    id_bytes  = data[offset : offset + id_len];   offset += id_len
    ad_bytes  = data[offset : offset + ad_len];   offset += ad_len
    sig_bytes = data[offset : offset + sig_len];  offset += sig_len
    uh_bytes  = data[offset : offset + uh_len];   offset += uh_len

    
    ad_bytes= hashlib.sha256(rp_id.encode()).digest()+ad_bytes

    cd = CollectedClientData.create(
        type="webauthn.get",
        challenge=challenge,
        origin=f"https://{rp_id}"
    )

    resp1 = AuthenticatorAssertionResponse(
        client_data=cd,
        authenticator_data=AuthenticatorData(ad_bytes),
        signature=sig_bytes,
        user_handle=uh_bytes if uh_len > 0 else None,
    )
    return AuthenticationResponse(
        raw_id=id_bytes,
        response=resp1,
        authenticator_attachment=AuthenticatorAttachment("platform")
    )
    
def deserialize_response(data: bytes):
    header_size = struct.calcsize(">BHHBBB")
    id_len, cd_len, ad_len, sig_len, uh_len, att_len = struct.unpack(">BHHBBB", data[:header_size])

    offset = header_size
    id_bytes        = data[offset : offset + id_len];      offset += id_len
    cd_bytes        = data[offset : offset + cd_len];      offset += cd_len
    ad_bytes        = data[offset : offset + ad_len];      offset += ad_len
    sig_bytes       = data[offset : offset + sig_len];     offset += sig_len
    uh_bytes        = data[offset : offset + uh_len];      offset += uh_len
    att_bytes       = data[offset : offset + att_len]

    resp1 = AuthenticatorAssertionResponse(
        client_data=CollectedClientData(cd_bytes),
        authenticator_data=AuthenticatorData(ad_bytes),
        signature=sig_bytes,
        user_handle=uh_bytes if uh_len > 0 else None,
    )
    return AuthenticationResponse(
        raw_id=id_bytes,
        response=resp1,
        authenticator_attachment=AuthenticatorAttachment(att_bytes.decode())
    )

def serialize_request(req):
    challenge_bytes = req.challenge if isinstance(req.challenge, bytes) else req.challenge.encode()
    rp_id_bytes = req.rp_id.encode()

    header = struct.pack(">HB", len(challenge_bytes), len(rp_id_bytes))
    return header + challenge_bytes + rp_id_bytes

def deserialize_request(data: bytes):
    header_size = struct.calcsize(">HB")
    challenge_len, rp_id_len = struct.unpack(">HB", data[:header_size])

    offset = header_size
    challenge_bytes = data[offset : offset + challenge_len];  offset += challenge_len
    rp_id_bytes     = data[offset : offset + rp_id_len]

    return PublicKeyCredentialRequestOptions(
        challenge=challenge_bytes,
        rp_id=rp_id_bytes.decode()
    )