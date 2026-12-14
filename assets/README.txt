Files the editor uses when it renders a video. Docker shares this folder with the
containers, so a file added here is used by the next render (no rebuild needed).

  bgMusic.mp3   optional: your own background music for every video. Without it, music
                is made in code for each video (core/render/music.py): for an advert one
                of five styles (pop, house, hip-hop, tropical, uplifting),
                so ads don't all sound alike; calm for a story. Either way it loops or is cut to the video's
                length, gets quieter while the voice speaks, and fades out at the end.
                Music can be switched off or made quieter on the final page.
  fonts/        the subtitle fonts people can choose (Poppins, Anton, Bebas Neue,
                Archivo Black). Free fonts under the SIL Open Font License: see the
                *-OFL.txt file next to each one.
  font1.ttf     optional: your own font, shown as "Classic". Without it, a system font.

Only use music and fonts you have the right to use.
