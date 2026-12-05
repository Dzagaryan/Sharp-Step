"""Read canonical native Bayer payloads and validate exposure-centre identity."""
from pathlib import Path
import argparse, hashlib, io, json
import numpy as np

PHASES={"RGGB":(0,0),"GRBG":(0,1),"GBRG":(1,0),"BGGR":(1,1)}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def validate_pixels(raw, pattern, bits):
    if pattern not in PHASES:
        raise ValueError("unverified CFA phase")
    if raw.ndim != 2 or raw.dtype.kind != "u" or raw.shape[0]<2 or raw.shape[1]<2:
        raise ValueError("expected native 2-D unsigned photosites")
    if bits not in (8,10,12,14,16) or raw.dtype.itemsize*8<bits or int(raw.max()) >= 2**bits:
        raise ValueError("inconsistent ADC depth or unpacking")
    return raw

def verified_unpack(meta,original,encoded,raw):
    fmt=meta["native_format"]
    if fmt=="camera_u16le":
        if original!=encoded:
            raise ValueError("unpacked camera stream differs from claimed original")
        if not meta.get("device_pixel_format") or not meta.get("acquisition_descriptor_sha256"):
            raise ValueError("camera transport metadata missing")
    elif fmt=="tiff_cfa":
        import tifffile
        with tifffile.TiffFile(io.BytesIO(original)) as f:
            page=f.pages[int(meta["native_ifd"])]
            if int(page.photometric)!=32803 or 33422 not in page.tags:
                raise ValueError("TIFF IFD lacks CFA photosite metadata")
            tag=np.array(list(page.tags[33422].value)).flatten().tolist()
            if tag!=["RGB".index(c) for c in meta["cfa"]]:
                raise ValueError("TIFF CFA tag disagrees with declared native phase")
            values=page.asarray()
            if values.ndim!=2 or values.shape!=raw.shape or not np.array_equal(values,raw):
                raise ValueError("canonical bytes differ from selected native CFA IFD")
    else:
        raise ValueError("unsupported physical source format")

def load_pixels(meta, directory):
    path=(directory/meta["payload"]).resolve()
    encoded=path.read_bytes()
    if meta["payload_sha256"]!=digest(encoded):
        raise ValueError("Bayer payload SHA-256 mismatch")
    original=(directory/meta["native_file"]).resolve().read_bytes()
    if meta["native_sha256"]!=digest(original):
        raise ValueError("native source SHA-256 mismatch")
    if original[:3]==b"\xff\xd8\xff":
        raise ValueError("JPEG source contains ISP pixels")
    if meta.get("encoding")!="bayer16le" or meta.get("transform")!="lossless_unpack":
        raise ValueError("expected canonical little-endian uint16 after lossless unpack only")
    height, width, stride=(int(meta[k]) for k in ("height","width","stride_bytes"))
    if width<=0 or height<=0 or stride < width*2 or stride%2 or len(encoded)!=height*stride:
        raise ValueError("frame length, stride or dimensions disagree")
    raw=np.frombuffer(encoded,dtype="<u2").reshape(height,stride//2)[:,:width]
    validate_pixels(raw,meta["cfa"],meta["bits"])
    verified_unpack(meta,original,encoded,raw)
    if meta["native_format"]=="camera_u16le":
        descriptor=(directory/meta["acquisition_descriptor"]).read_bytes()
        if digest(descriptor)!=meta["acquisition_descriptor_sha256"]:
            raise ValueError("camera transport descriptor hash mismatch")
    return raw

def levels(meta,a):
    black=np.array(meta["black_dn"],float).reshape(2,2)
    white=float(meta["white_dn"])
    if not np.all(np.isfinite(black)) or not black.min()>=0 or not white>black.max() or white>=2**meta["bits"]:
        raise ValueError("invalid per-site black or white levels")
    if not all(np.isfinite(float(meta[k])) and float(meta[k])>0 for k in ("analog_gain","electrons_per_dn")):
        raise ValueError("gain calibration missing")
    out=a.astype("f4")
    for y in range(2):
        for x in range(2):
            out[y::2,x::2]=(out[y::2,x::2]-black[y,x])/(white-black[y,x])
    return out

def crop_rggb(a,pattern,x,y,width=384,height=216):
    oy,ox=PHASES[pattern]
    x+=int((x%2)!=ox)
    y+=int((y%2)!=oy)
    if x<0 or y<0 or x+width>a.shape[1] or y+height>a.shape[0]:
        raise ValueError("CFA-preserving window is outside image")
    return a[y:y+height,x:x+width],(x,y)

def row_centres(meta):
    rise=int(meta["exposure_rise_ns"])
    fall=int(meta["exposure_fall_ns"])
    duration=(fall-rise)*1e-6
    if rise<0 or duration<=0 or not np.isfinite(float(meta["measured_exposure_ms"])) or abs(duration-float(meta["measured_exposure_ms"]))>.05:
        raise ValueError("measured exposure and edges disagree")
    if meta["edge_row"]!="first_physical_row":
        raise ValueError("exposure pulse row definition is unspecified")
    row_ns=float(meta["row_period_ns"])
    if not np.isfinite(row_ns) or row_ns<0 or meta["readout_direction"] not in ("top_down","bottom_up"):
        raise ValueError("invalid rolling shutter geometry")
    positions=np.array([0,(meta["height"]-1)/2,meta["height"]-1])
    if meta["readout_direction"]=="bottom_up":
        positions=positions[::-1]
    # Subtracting the integer pulse origin before adding row fractions avoids epoch precision loss.
    return rise, (fall-rise)/2 + row_ns*positions

def pair_diagnostics(p,q,cal):
    if (p["session"],p["pulse_id"])!=(q["session"],q["pulse_id"]):
        raise ValueError("different source session or pulse identity")
    if p["serial"]==q["serial"] or p["native_sha256"]==q["native_sha256"]:
        raise ValueError("moving-scene reference must have independent camera and bytes")
    if p["clock"]!=q["clock"] or p["clock"]!=cal["verified_clock"]:
        raise ValueError("unverified common clock")
    a,one=row_centres(p); b,two=row_centres(q)
    # This profile is suitable for equal active fields and registered rows.
    # A non-identity camera map for RS needs a calibrated per-pixel row-time map.
    if p["height"]!=q["height"] or not cal["matched_row_geometry"]:
        raise ValueError("provide equal active rows and a verified matched row geometry")
    skew=float(np.max(np.abs((a-b)+one-two)))*1e-6 + float(cal["sync_bound_ms"])
    if any(not np.isfinite(float(cal[k])) or float(cal[k])<0 for k in
           ("sync_bound_ms","speed95_px_s","registration_px","gray_error_frac","reference_noise_ratio")):
        raise ValueError("invalid calibration bounds")
    v=float(cal["speed95_px_s"])
    stats=dict(skew_ms=skew, time_error_px=v*skew/1000, ref_blur_px=v*float(q["measured_exposure_ms"])/1000,
               registration_px=float(cal["registration_px"]), gray_error_frac=float(cal["gray_error_frac"]),
               reference_noise_ratio=float(cal["reference_noise_ratio"]))
    limit=dict(skew_ms=.25,time_error_px=.15,ref_blur_px=.25,registration_px=.15,
               gray_error_frac=.01,reference_noise_ratio=.05)
    stats["failures"]=[k for k,maxval in limit.items() if not np.isfinite(stats[k]) or stats[k]>maxval]
    return stats

def audit_manifest(path):
    data=json.loads(path.read_text())
    seen=set()
    pulses=set()
    rows=[]
    for pair in data["pairs"]:
        p,q=pair["input"],pair["reference"]
        pulse=(p["session"],p["pulse_id"])
        if pulse in pulses:
            raise ValueError("repeated exposure pulse in one session")
        pulses.add(pulse)
        for m in (p,q):
            key=(m["serial"],m["session"],m["frame_id"])
            if key in seen:
                raise ValueError("camera frame reused")
            seen.add(key)
            raw=load_pixels(m,path.parent)
            linear=levels(m,raw)
            crop_rggb(linear,m["cfa"],*data["crop_origin_xy"])
        out=pair_diagnostics(p,q,data["calibration"])
        out.update(session=p["session"],pulse_id=p["pulse_id"],input_frame=p["frame_id"],ref_frame=q["frame_id"])
        rows.append(out)
    if not rows:
        raise ValueError("empty acquisition")
    return rows

if __name__=="__main__":
    pp=argparse.ArgumentParser()
    pp.add_argument("manifest",type=Path)
    aa=pp.parse_args()
    rows=audit_manifest(aa.manifest)
    print(json.dumps(rows,indent=2,allow_nan=False))
    raise SystemExit(any(r["failures"] for r in rows))
