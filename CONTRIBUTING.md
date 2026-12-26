# Contributing

Thank you for helping. Small steps are the best ones: one bug, one character or one idea at a time.

## Report a bug

[Open an issue](https://github.com/huelab-byte/claude3d/issues/new/choose) and add

1. what you wrote and what you expected,
2. what happened, with a picture if it is about a picture,
3. the text that `.\studio doctor` prints.

**Never post your key.** It stands in `.env.local`, and that file is for you alone.

## Suggest something

A new place, a prop, an action, a kind of film? Open an issue and describe the story you would like to tell with it. That helps more than a list of features.

## Send a change

1. Fork the repository and make a branch.
2. Set it up with `/setup` in Claude, or with `powershell -ExecutionPolicy Bypass -File setup.ps1`.
3. Read [CLAUDE.md](CLAUDE.md). It explains how the parts hang together and what went wrong before.
4. Change what you want to change, then test it:

   ```powershell
   .\studio test code words library plan guides    # about a minute, draws almost nothing
   .\studio test                                   # everything, a few minutes
   ```
5. Send a pull request and say in a few sentences what is better now. A picture says more than ten sentences.

## A new character

`assets/characters/<name>/build.py` describes the look, `.\studio build <name>` models it. The easiest start is a copy of a similar one, or the message `/character ...` in Claude.

- It has to be **your own design**. Never copy a character from a film, a series or a game.
- Put `build.py` and `asset.json` into the pull request, not the `.blend` file: every computer models its own.
- Show its `preview.png` in the text of the pull request.

## House rules

- Text files are UTF-8, code is written for Python 3.11 and newer.
- No finished videos, sounds or drawn pictures in the repository; `.gitignore` keeps them out.
- No keys, no private paths, nothing from other people's films.
- Be friendly.

By sending a change you agree that it is published under the [MIT License](LICENSE).
