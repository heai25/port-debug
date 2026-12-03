/// Compare real libopus against the vendored decoder, whole packet and per stream.
fn handbuilt() -> Vec<Vec<u8>> {
    let tone: Vec<i16> = (0..480).map(|i| (i as i32 * 300).wrapping_mul(5) as i16).collect();
    let mut sub = Vec::new();
    for k in 0..4 {
        let mut e = libopus_sys::Encoder::new(48000, 1).unwrap();
        let mut o = vec![0u8; 4000];
        let n = e.encode(&tone, &mut o).unwrap();
        let plain = o[..n].to_vec();
        if k < 3 {
            let mut v = vec![plain[0], (plain.len() - 1) as u8];
            v.extend_from_slice(&plain[1..]);
            sub.push(v);
        } else {
            sub.push(plain);
        }
    }
    sub
}

fn main() {
    let mapping = [0u8, 1, 2, 3, 255, 255];
    let mut enc = libopus_sys::MSEncoder::new(48000, 6, 4, 0, &mapping).unwrap();
    let pcm: Vec<i16> = (0..480 * 6).map(|i| (i as i32 * 300).wrapping_mul(5) as i16).collect();
    let mut out = vec![0u8; 4000];
    let len = enc.encode(&pcm, &mut out).unwrap();
    let packet = out[..len].to_vec();
    let mut d = libopus_sys::Decoder::new(48000, 6, 4, 0, &mapping).unwrap();
    let mut want = vec![0i16; 480 * 6];
    println!("reference len {} libopus decoded {}", len, d.decode(&packet, &mut want));
    let mut vd = opus_decoder::OpusMultistreamDecoder::new(48000, 6, 4, 0, &mapping).unwrap();
    let mut got = vec![0i16; 480 * 6];
    match vd.decode(&packet, &mut got, false) {
        Ok(n) => println!("reference vendored decoded {}", n),
        Err(e) => println!("reference vendored rejected: {:?}", e),
    }

    let sub = handbuilt();
    let mut hand = Vec::new();
    for s in &sub {
        hand.extend_from_slice(s);
    }
    println!("hand-built len {} sub lengths {:?}", hand.len(), sub.iter().map(|s| s.len()).collect::<Vec<_>>());
    let mut vd2 = opus_decoder::OpusMultistreamDecoder::new(48000, 6, 4, 0, &mapping).unwrap();
    let mut got2 = vec![0i16; 480 * 6];
    match vd2.decode(&hand, &mut got2, false) {
        Ok(n) => println!("hand-built vendored decoded {}", n),
        Err(e) => println!("hand-built vendored rejected: {:?}", e),
    }

    // Byte-for-byte, per stream: the single-stream decoder wants TOC + frame
    // payload, with the self-delimited size byte removed.
    let tone: Vec<i16> = (0..480).map(|i| (i as i32 * 300).wrapping_mul(5) as i16).collect();
    let mut e = libopus_sys::Encoder::new(48000, 1).unwrap();
    let mut o = vec![0u8; 4000];
    let n = e.encode(&tone, &mut o).unwrap();
    let plain = o[..n].to_vec();
    let mut ground = vec![0i16; 480];
    let rg = libopus_sys::Decoder::new(48000, 1, 1, 0, &[0]).unwrap().decode(&plain, &mut ground);
    let mut sd = opus_decoder::OpusDecoder::new(48000, 1).unwrap();
    let mut b = vec![0i16; 480];
    let rb = sd.decode(&plain, &mut b, false);
    println!("plain len {n} libopus {rg} vendored on plain {rb:?} equal {}", ground == b);
    let diff: Vec<i64> = ground.iter().zip(b.iter()).map(|(g, v)| (g - v).abs() as i64).collect();
    let mean = diff.iter().sum::<i64>() / diff.len() as i64;
    println!("sample diff mean {mean} max {} ground {:?} vendored {:?}",
        diff.iter().max().unwrap(), &ground[..8], &b[..8]);

    for k in 0..4 {
        let s = &sub[k];
        // TOC + payload, framing byte dropped.
        let mut frame = vec![s[0]];
        frame.extend_from_slice(&s[2..]);
        let mut buf = vec![0i16; 480];
        match sd.decode(&frame, &mut buf, false) {
            Ok(n) => println!("stream {k} vendored on TOC+payload len {} -> {n}, equal to ground {}", frame.len(), buf == ground),
            Err(e) => println!("stream {k} vendored on TOC+payload len {} rejected: {e:?}", frame.len()),
        }
        let mut whole = vec![0i16; 480];
        match sd.decode(s, &mut whole, false) {
            Ok(n) => println!("stream {k} vendored on the whole sub-packet -> {n}, equal to ground {}", whole == ground),
            Err(e) => println!("stream {k} vendored on the whole sub-packet rejected: {e:?}"),
        }
    }
}
